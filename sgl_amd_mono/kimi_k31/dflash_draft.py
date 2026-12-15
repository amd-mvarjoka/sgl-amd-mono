# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 DFLASH draft on gfx950: MonoSpec and fused output-convolution + MLP forward.

The Kimi-K3.1 DFLASH draft (``RadixArk/Kimi-K3.1-Dflash2-Preview``) is a
``DFlash2DraftModel`` of five MLA layers (``hidden_size=7168``, 96 heads,
``kv_lora_rank=512``) with a grouped dynamic convolution around each attention and
MLP (2 taps, 16-channel groups). Muse Spark's DFlash2 draft shares the architecture
and model type; ``sgl_amd_mono/dflash2_draft.py`` selects this spec by hidden size.

Each routed draft step keeps SGLang's attention half of a layer: the attention
convolution's ``prepare`` and the MLA attention, whose ``o_proj`` all-reduces. One
persistent ``dflash_draft_post`` launch replaces the rest: the attention convolution's
``finish`` + residual add + ``post_attention_layernorm``, the MLP convolution's
projection and ``prepare``, ``gate_up_proj``, ``SiLU * up``, ``down_proj`` + all-reduce,
and the MLP convolution's ``finish`` inside the next ``input_layernorm`` (the last
layer's ``model.norm``).
"""

from __future__ import annotations

import logging
import sys

import torch
import torch.distributed as dist

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.common.precompile import compile_only
from sgl_amd_mono.kimi_k31 import draft as dspark
from sgl_amd_mono.kimi_k31.gfx950 import dflash_draft_post as ddp

logger = logging.getLogger(__name__)

TP = ddp.TP
NUM_LAYERS = 5

DRAFT_CONFIG = dict(
    model_type="qwen3",
    hidden_size=ddp.H,
    num_hidden_layers=NUM_LAYERS,
    intermediate_size=ddp.I * TP,
    num_attention_heads=96,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
)
DFLASH_CONFIG = dict(
    attention_mode="mla",
    conv_kernel_size=ddp.TAPS,
    conv_group_size=ddp.GS,
)

# Draft blocks of 2..16 rows (--speculative-num-draft-tokens), whole blocks up to the
# launch's row limit
DRAFT_WIDTHS = tuple(
    sorted(
        {t * b for t in range(ddp.TAPS, 17) for b in range(1, 17) if t * b <= ddp.MAX_M}
    )
)

# The kernel test's bounds against F.linear, all_reduce, RMSNorm and the convolution
# in FP32; draft_post_mlp's until measured on MI355X.
DRAFT_NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "dflash_draft_post.hidden.cosine": 0.999,
        "dflash_draft_post.hidden.rel": 0.03,
    },
)

# The SGLang draft sources this module reproduces (``_Draft.forward`` and the fused
# launch), pinned by ``source_digest``. A mismatch keeps the stock draft on every TP
# rank. Update a digest only after checking the upstream diff against the reproduction.
REVIEWED_SOURCES: dict[tuple[str, str], str] = {
    ("sglang.srt.models.dflash", "DFlashDraftModel.forward"): "c54cb3767c90f027",
    ("sglang.srt.models.dflash", "DFlashDecoderLayer.forward"): "4a88c89a4f06e579",
    ("sglang.srt.models.dflash", "DFlashMLP.forward"): "4c922b884dab5c2e",
    ("sglang.srt.models.dflash", "DFlashGroupedConv.prepare"): "265b7e19b3882b65",
    ("sglang.srt.models.dflash", "DFlashGroupedConv.finish"): "2569bbca4326ad9f",
    (
        "sglang.srt.models.dflash",
        "DFlashGroupedConv.finish_add_norm",
    ): "0db40ab3c1dcc83b",
    ("sglang.srt.models.dflash", "DFlashGroupedConv._convolve"): "2886c6c8a32d6b2e",
    ("sglang.srt.models.dflash", "_grouped_conv"): "9b3d61f022f1b10a",
}

# Pinned statically by test/unit/test_contract.py
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "deadline_s",
        "key",
        "rows",
        "widths",
    ),
    "srt/models/dflash.py": (
        "BumpAllocator",
        "DFlashDecoderLayer",
        "DFlashDraftModel",
        "DFlashGroupedConv",
        "DFlashMLAAttention",
        "DFlashMLP",
        "_grouped_conv",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "forward(get_embedding)",
        "forward(pp_proxy_tensors)",
        "forward(zero_allocator)",
        "embed_tokens",
        '"forward_embed"',
        "_embed_cast_dtype",
        "use_hc",
        "block_size",
        "layers",
        "norm",
        "input_layernorm",
        "post_attention_layernorm",
        "post_self_attn_layernorm",
        "post_feedforward_layernorm",
        "attention_conv",
        "mlp_conv",
        "self_attn",
        "mlp",
        "act_fn",
        "gate_up_proj",
        "down_proj",
        "base_kernel",
        "kernel_projection",
        "taps",
        "group_size",
        "num_groups",
        "prepare",
        "finish",
        "finish_add_norm",
        "_convolve",
    ),
    "srt/models/deepseek_v2.py": ("o_proj",),
    "srt/layers/activation.py": ("SiluAndMul",),
    "srt/layers/layernorm.py": ("RMSNorm",),
    "srt/layers/linear.py": (
        "MergedColumnParallelLinear",
        "ReplicatedLinear",
        "RowParallelLinear",
        "bias",
        "quant_method",
        "reduce_results",
        "tp_group",
        "weight",
    ),
    "srt/layers/quantization/unquant.py": ("UnquantizedLinearMethod",),
    "srt/layers/logits_processor.py": (
        "LogitsProcessorOutput",
        "next_token_logits",
        "hidden_states",
    ),
    "srt/runtime_context.py": ("get_parallel", "get_spec", "tp_size", "tp_rank"),
    "srt/configs/draft_parallel.py": ("tp_group",),
    "srt/distributed/parallel_state.py": ("cpu_group", "ranks"),
    "srt/arg_groups/fields/spec.py": ("speculative_num_draft_tokens",),
}


def _reviewed_source(mod_name: str, qualname: str):
    obj = sys.modules[mod_name]
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _source_drift_reasons() -> list[str]:
    reasons = []
    for (mod_name, qualname), want in REVIEWED_SOURCES.items():
        where = f"{mod_name}.{qualname}"
        try:
            got = dspark.source_digest(_reviewed_source(mod_name, qualname))
        except Exception as exc:
            reasons.append(f"{where}: source unavailable ({type(exc).__name__})")
            continue
        if got != want:
            reasons.append(f"{where} source {got} is not the reviewed {want}")
    return reasons


def _block_size(model) -> int:
    """The rows of a draft block, as the DFLASH worker resolves them before it calls
    ``set_block_size`` (after the model loads and this spec attaches)."""
    from sglang.srt.runtime_context import get_spec

    num_draft = getattr(get_spec(), "speculative_num_draft_tokens", None)
    block = model.block_size if num_draft is None else num_draft
    if type(block) is not int or block < 1:
        raise ValueError(f"DFLASH draft block size {block!r} is not a positive int")
    return block


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    reasons: list[str] = []
    for key, want in DRAFT_CONFIG.items():
        got = getattr(hf_config, key, None)
        if type(got) is not type(want) or got != want:
            reasons.append(f"draft {key} {got!r}: the kernels take {want!r}")
    eps = getattr(hf_config, "rms_norm_eps", None)
    if not dspark._is_valid_eps(eps):
        reasons.append(f"draft rms_norm_eps {eps!r}: the kernels take {ddp.EPS}")
    act = getattr(hf_config, "hidden_act", "silu")
    if act != "silu":
        reasons.append(f"draft hidden_act {act!r}: the kernels take 'silu'")
    dc = getattr(hf_config, "dflash_config", None) or {}
    for key, want in DFLASH_CONFIG.items():
        got = dc.get(key) if isinstance(dc, dict) else getattr(dc, key, None)
        if got != want:
            reasons.append(
                f"draft dflash_config.{key} {got!r}: the kernels take {want!r}"
            )
    if dc.get("use_hc") if isinstance(dc, dict) else getattr(dc, "use_hc", False):
        reasons.append(
            "draft dflash_config.use_hc: hyper-connection drafts are not served"
        )
    return reasons


def _check_conv(conv, label: str, device) -> list[str]:
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.dflash import DFlashGroupedConv

    if type(conv) is not DFlashGroupedConv:
        return [f"{label}: {type(conv).__name__} is not DFlashGroupedConv"]
    reasons = []
    for name, want in (
        ("taps", ddp.TAPS),
        ("group_size", ddp.GS),
        ("num_groups", ddp.G),
    ):
        if not dspark._is_exact_int(getattr(conv, name, None), want):
            reasons.append(f"{label}.{name} {getattr(conv, name, None)!r} != {want}")
    overridden = [
        name
        for name in ("prepare", "finish", "finish_add_norm", "_convolve")
        if name in vars(conv)
    ]
    if overridden:
        reasons.append(f"{label}: instance overrides of {overridden} are not supported")
    reasons += dspark._check_bf16_tensor(
        getattr(conv, "base_kernel", None),
        (2, ddp.TAPS, ddp.H),
        f"{label}.base_kernel",
        device,
    )
    proj = getattr(conv, "kernel_projection", None)
    if type(proj) is not ReplicatedLinear:
        reasons.append(
            f"{label}.kernel_projection: {type(proj).__name__} is not ReplicatedLinear"
        )
        return reasons
    if proj._forward_hooks or proj._forward_pre_hooks or "forward" in vars(proj):
        reasons.append(
            f"{label}.kernel_projection: hooks or overrides are not supported"
        )
    if getattr(proj, "bias", None) is not None:
        reasons.append(f"{label}.kernel_projection: bias is not supported")
    if type(getattr(proj, "quant_method", None)) is not UnquantizedLinearMethod:
        reasons.append(
            f"{label}.kernel_projection: quantized weights are not supported"
        )
    reasons += dspark._check_bf16_tensor(
        getattr(proj, "weight", None),
        (ddp.NKP, ddp.H),
        f"{label}.kernel_projection.weight",
        device,
    )
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.dflash import (
        DFlashDecoderLayer,
        DFlashDraftModel,
        DFlashMLAAttention,
        DFlashMLP,
    )
    from sglang.srt.runtime_context import get_parallel

    reasons: list[str] = []
    if (
        getattr(type(model), "forward", None) is not DFlashDraftModel.forward
        or not dspark._forward_sig_matches_stock(DFlashDraftModel.forward)
        or "forward" in vars(model)
    ):
        reasons.append(
            f"draft model {type(model).__name__}.forward is not DFlashDraftModel.forward"
        )
    # SGLang before sgl-project/sglang#55468 has no hyper-connection drafts
    if getattr(model, "use_hc", False) is not False:
        reasons.append("draft model: hyper-connection drafts are not served")
    try:
        block = _block_size(model)
    except ValueError as exc:
        reasons.append(str(exc))
    else:
        if block < ddp.TAPS:
            reasons.append(
                f"draft block size {block}: the convolution needs {ddp.TAPS}"
            )
    tp_size = get_parallel().tp_size
    if not dspark._is_exact_int(tp_size, TP):
        reasons.append(f"draft TP {tp_size!r}: the kernels take TP {TP}")
    layers = tuple(getattr(model, "layers", ()))
    if len(layers) != NUM_LAYERS:
        reasons.append(f"draft layer count {len(layers)} != {NUM_LAYERS}")
        return reasons
    reasons += dspark._tp_membership_reasons(
        layers, getattr(get_parallel(), "tp_group", None)
    )

    norm_w = getattr(getattr(model, "norm", None), "weight", None)
    device = None
    if isinstance(norm_w, torch.Tensor):
        if norm_w.device.type != "cuda" or norm_w.device.index is None:
            reasons.append(
                f"draft model.norm.weight: device {norm_w.device} is not a GPU"
            )
        else:
            device = norm_w.device
    reasons += dspark._check_rms_norm(
        getattr(model, "norm", None), RMSNorm, "draft model.norm", device
    )

    for i, layer in enumerate(layers):
        label = f"draft layer {i}"
        if type(layer) is not DFlashDecoderLayer:
            reasons.append(f"{label}: {type(layer).__name__} is not DFlashDecoderLayer")
            continue
        if not dspark._has_stock_module_call(layer):
            reasons.append(f"{label}: custom forward hook or override is not supported")
        for name in ("post_self_attn_layernorm", "post_feedforward_layernorm"):
            if getattr(layer, name, None) is not None:
                reasons.append(f"{label}: {name} is not supported")
        for name in ("input_layernorm", "post_attention_layernorm"):
            reasons += dspark._check_rms_norm(
                getattr(layer, name, None), RMSNorm, f"{label} {name}", device
            )
        reasons += _check_conv(
            getattr(layer, "attention_conv", None), f"{label} attention_conv", device
        )
        reasons += _check_conv(
            getattr(layer, "mlp_conv", None), f"{label} mlp_conv", device
        )
        attn = getattr(layer, "self_attn", None)
        if type(attn) is not DFlashMLAAttention:
            reasons.append(
                f"{label}: self_attn {type(attn).__name__} is not DFlashMLAAttention"
            )
        elif getattr(getattr(attn, "o_proj", None), "reduce_results", None) is not True:
            # the launch reads the attention output full width
            reasons.append(f"{label}: self_attn.o_proj must all-reduce its output")
        mlp = getattr(layer, "mlp", None)
        if type(mlp) is not DFlashMLP:
            reasons.append(f"{label}: mlp {type(mlp).__name__} is not DFlashMLP")
            continue
        if not dspark._has_stock_module_call(mlp):
            reasons.append(
                f"{label}: mlp custom forward hook or override is not supported"
            )
        act = getattr(mlp, "act_fn", None)
        if type(act) is not SiluAndMul:
            reasons.append(
                f"{label}: mlp.act_fn {type(act).__name__} is not SiluAndMul"
            )
        elif not dspark._has_stock_fused_op_backend(act):
            reasons.append(
                f"{label}: mlp.act_fn custom fused-op backend is not supported"
            )
        reasons += dspark._check_unquant_linear(
            getattr(mlp, "gate_up_proj", None),
            MergedColumnParallelLinear,
            UnquantizedLinearMethod,
            (ddp.GU, ddp.H),
            f"{label} gate_up_proj",
            need_reduce=False,
            device=device,
        )
        reasons += dspark._check_unquant_linear(
            getattr(mlp, "down_proj", None),
            RowParallelLinear,
            UnquantizedLinearMethod,
            (ddp.H, ddp.I),
            f"{label} down_proj",
            need_reduce=True,
            device=device,
        )
    return reasons


def _check_bf16_rows(t, rows: int, width: int, label: str, device) -> None:
    if (
        not isinstance(t, torch.Tensor)
        or t.layout != torch.strided
        or t.device != device
        or t.dtype != torch.bfloat16
        or tuple(t.shape) != (rows, width)
    ):
        raise RuntimeError(
            f"kimi_k31 DFLASH draft: unexpected {label} {getattr(t, 'dtype', None)} "
            f"{tuple(getattr(t, 'shape', ()))} on {getattr(t, 'device', None)}, want "
            f"bfloat16 {(rows, width)} on {device}"
        )


class DraftRunner:
    """Per-rank FlyDSL runner for the 5 fused ``dflash_draft_post`` layer launches."""

    def __init__(
        self,
        layers,
        w_final: torch.Tensor,
        widths: tuple[int, ...],
        block_size: int,
        rank: int,
        npes: int,
        cpu_group,
        device,
        deadline_s: float,
    ):
        self.rank = rank
        self.npes = npes
        self.device = torch.device(device)
        self.block_size = block_size
        prep_ok, prep_err = True, ""
        try:
            dspark._ensure_writable_flydsl_cache()
            if self.device.type != "cuda" or self.device.index is None:
                raise ValueError(
                    f"DraftRunner requires an indexed GPU device, got {self.device}"
                )
            self.widths = frozenset(widths)
            self.fault_site, self.fault_after = guard.fault_injection(rank) or (0, 0)
            self.max_w = max(widths)
            self.views = [
                {
                    "w_post": layer.post_attention_layernorm.weight,
                    "base_a": layer.attention_conv.base_kernel,
                    "w_kp": layer.mlp_conv.kernel_projection.weight,
                    "base_m": layer.mlp_conv.base_kernel,
                    "w_gu": layer.mlp.gate_up_proj.weight,
                    "w_down": layer.mlp.down_proj.weight,
                    "w_next": (
                        layers[i + 1].input_layernorm.weight
                        if i + 1 < len(layers)
                        else w_final
                    ),
                }
                for i, layer in enumerate(layers)
            ]
            # One max-capacity layout: every width's flag regions at the same offsets
            cap_plan = ddp.plan(self.max_w, block_size, layout_m=self.max_w)
            self.max_half = cap_plan.peer_offsets[1]
            max_scratch = cap_plan.scratch_bytes()
        except Exception as exc:
            prep_ok, prep_err = False, str(exc)
        dspark._collective_check(prep_ok, prep_err, npes, cpu_group, "pre-init")

        with torch.cuda.device(self.device):
            self.peers = PeerBuffer(
                2 * self.max_half + guard.FLAG_BYTES,
                cpu_group,
                rank,
                npes,
                self.device,
            )
            alloc_ok, alloc_err = True, ""
            try:
                self.peers.bytes.zero_()
                self.scratch = torch.zeros(
                    max_scratch, dtype=torch.uint8, device=self.device
                )
                self.cnts = {
                    w: torch.zeros(
                        ddp.counters(w), dtype=torch.int32, device=self.device
                    )
                    for w in widths
                }
                self.epoch = torch.zeros(
                    guard.GUARD_WORDS, dtype=torch.int32, device=self.device
                )
                ticks = guard.deadline_ticks(float(deadline_s))
                lo = ticks & 0xFFFFFFFF
                self.epoch[guard.GUARD_DEADLINE] = (
                    lo - (1 << 32) if lo >= 1 << 31 else lo
                )
                self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
                self.res_buf = tuple(
                    torch.empty(
                        (self.max_w, ddp.SL), dtype=torch.bfloat16, device=self.device
                    )
                    for _ in range(2)
                )
                self.h_buf = tuple(
                    torch.empty(
                        (self.max_w, ddp.H), dtype=torch.bfloat16, device=self.device
                    )
                    for _ in range(2)
                )
                # local zeroing completes before any peer can write
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                alloc_ok, alloc_err = False, str(exc)
        dspark._collective_check(alloc_ok, alloc_err, npes, cpu_group, "buffer-init")

        self._kernels: dict[int, object] = {}
        compile_ok, compile_err = True, ""
        try:
            ordered = sorted(widths)
            start = len(ordered) * rank // max(npes, 1)
            with torch.cuda.device(self.device):
                for w in ordered[start:] + ordered[:start]:
                    compile_only(self.kernel(w))
        except Exception as exc:
            compile_ok, compile_err = False, str(exc)
        dspark._collective_check(
            compile_ok, compile_err, npes, cpu_group, "kernel-compile"
        )

    def kernel(self, rows: int):
        if rows not in self._kernels:
            self._kernels[rows], _ = ddp.build_dflash_draft_post(
                rows,
                block_size=self.block_size,
                launches=NUM_LAYERS,
                eps=ddp.EPS,
                layout_m=self.max_w,
                fault_site=self.fault_site,
                fault_after=self.fault_after,
            )
        return self._kernels[rows]

    def begin_step(self) -> None:
        self.epoch[0].add_(1)

    def launch_layer(
        self,
        layer_i: int,
        rows: int,
        attn_out: torch.Tensor,
        delta: torch.Tensor,
        res0: torch.Tensor,
        stream,
    ) -> torch.Tensor:
        """``attn_out [rows, H]``: the attention output, all-reduced. ``delta``: the
        attention convolution's side-1 deltas ``[rows, TAPS, G]`` from ``prepare``."""
        _check_bf16_rows(attn_out, rows, ddp.H, "attn_out", self.device)
        attn_out = dspark._ensure_aligned_contiguous(attn_out)
        if (
            not isinstance(delta, torch.Tensor)
            or delta.device != self.device
            or delta.dtype != torch.bfloat16
            or tuple(delta.shape) != (rows, ddp.TAPS, ddp.G)
            or delta.stride()[1:] != (ddp.G, 1)
            or delta.stride(0) < ddp.TAPS * ddp.G
        ):
            raise RuntimeError(
                f"kimi_k31 DFLASH draft layer {layer_i}: unexpected conv deltas "
                f"{getattr(delta, 'dtype', None)} {tuple(getattr(delta, 'shape', ()))} "
                f"strides {getattr(delta, 'stride', lambda: ())()}, want bfloat16 "
                f"{(rows, ddp.TAPS, ddp.G)} with a unit group stride"
            )

        if layer_i == 0:
            _check_bf16_rows(res0, rows, ddp.H, "res0", self.device)
            res_owner = dspark._ensure_aligned_contiguous(res0)
            res_byte_off = 2 * self.rank * ddp.SL
            res_stride = ddp.H
        else:
            res_owner = self.res_buf[(layer_i - 1) % 2]
            res_byte_off = 0
            res_stride = ddp.SL

        res_out = self.res_buf[layer_i % 2]
        if layer_i == NUM_LAYERS - 1:
            # Not h_buf: an eager forward's result stays valid across later forwards.
            # Under graph replay this is the captured output, which (like every
            # graph output) the next replay overwrites.
            h_out = torch.empty((rows, ddp.H), dtype=torch.bfloat16, device=self.device)
        else:
            h_out = self.h_buf[layer_i % 2][:rows]

        v = self.views[layer_i]
        self.kernel(rows)(
            attn_out.data_ptr(),
            delta.data_ptr(),
            delta.stride(0),
            v["base_a"].data_ptr(),
            res_owner.data_ptr() + res_byte_off,
            res_stride,
            v["w_post"].data_ptr(),
            v["w_kp"].data_ptr(),
            v["base_m"].data_ptr(),
            v["w_gu"].data_ptr(),
            v["w_down"].data_ptr(),
            v["w_next"].data_ptr(),
            res_out.data_ptr(),
            h_out.data_ptr(),
            self.cnts[rows].data_ptr(),
            self.scratch.data_ptr(),
            self.peers.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            layer_i,
            stream=stream,
        )
        return h_out


class _Draft:
    """Installed forward for Kimi-K3.1's DFLASH ``DFlash2DraftModel``."""

    def __init__(self, model, original, runner: DraftRunner):
        self.model = model
        self.original = original
        self.runner = runner
        self._layers = tuple(model.layers)
        self._reported_keys = set()

    def _report_capture(self, key):
        if not torch.cuda.is_current_stream_capturing() or key in self._reported_keys:
            return
        self._reported_keys.add(key)
        logger.info(
            "monokernel %s on gfx950 runs %s steps of batch size %d x %d tokens "
            "in a captured graph",
            SPEC.name,
            key.forward_mode,
            key.batch_size,
            key.tokens_per_request,
        )

    def forward(self, plan, *args, **kwargs):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.utils import BumpAllocator

        try:
            bound = dspark._FORWARD_SIG.bind(*args, **kwargs)
        except TypeError:
            return self.original(*args, **kwargs)
        bound.apply_defaults()
        if (
            bound.arguments["get_embedding"] is not False
            or bound.arguments["pp_proxy_tensors"] is not None
        ):
            return self.original(*args, **kwargs)
        # SGLang routes only keys of supported widths; the block size the launches were
        # built for is the one the worker set. Every rank sees the same.
        rows = int(plan.key.rows)
        if (
            rows not in self.runner.widths
            or self.model.block_size != self.runner.block_size
        ):
            return self.original(*args, **kwargs)

        input_ids = bound.arguments["input_ids"]
        positions = bound.arguments["positions"]
        forward_batch = bound.arguments["forward_batch"]
        input_embeds = bound.arguments["input_embeds"]
        if input_embeds is None:
            embed = getattr(self.model, "embed_tokens", None)
            if not callable(embed):
                embed = getattr(self.model, "forward_embed", None)
            if not callable(embed):
                return self.original(*args, **kwargs)

        with torch.cuda.device(self.runner.device), torch.no_grad():
            if input_embeds is None:
                input_embeds = embed(input_ids)
            cast_dtype = self.model._embed_cast_dtype
            if cast_dtype is not None:
                input_embeds = input_embeds.to(cast_dtype)
            # the key's rows are input_ids' rows, so a mismatch is a caller bug
            _check_bf16_rows(
                input_embeds, rows, ddp.H, "embeddings", self.runner.device
            )

            stream = torch.cuda.current_stream(device=self.runner.device)
            res0 = dspark._ensure_aligned_contiguous(input_embeds)
            # two fp8 bmm scales a layer, as DFlashDraftModel.forward allocates them
            zero_allocator = BumpAllocator(
                buffer_size=2 * len(self._layers),
                dtype=torch.float32,
                device=res0.device,
            )
            hidden = self._layers[0].input_layernorm(res0)
            self.runner.begin_step()
            for i, layer in enumerate(self._layers):
                hidden, delta = layer.attention_conv.prepare(hidden)
                attn_out = layer.self_attn(
                    positions=positions,
                    hidden_states=hidden,
                    forward_batch=forward_batch,
                    zero_allocator=zero_allocator,
                )
                hidden = self.runner.launch_layer(
                    i, rows, attn_out, delta, res0, stream
                )
            self._report_capture(plan.key)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)


def _agree_build_plan(parallel, widths: tuple[int, ...]) -> tuple[int, ...] | None:
    """Agree on nonempty widths, or return None for stock drafting on source drift."""
    local_widths = tuple(sorted(set(widths)))
    cpu_group = getattr(getattr(parallel, "tp_group", None), "cpu_group", None)
    if not dspark._is_exact_int(getattr(parallel, "tp_size", None), TP):
        raise RuntimeError(f"kimi_k31 DFLASH draft requires TP={TP}")
    if cpu_group is None:
        raise RuntimeError("kimi_k31 DFLASH draft requires tp_group.cpu_group")
    votes: list = [None] * TP
    dist.all_gather_object(
        votes, (local_widths, _source_drift_reasons()), group=cpu_group
    )
    if any(vote is None or vote[0] != local_widths for vote in votes):
        raise RuntimeError(f"kimi_k31 DFLASH draft ranks disagree on widths: {votes}")
    if not local_widths:
        raise RuntimeError("kimi_k31 DFLASH draft build received empty widths")
    for rank, (_, reasons) in enumerate(votes):
        if reasons:
            if parallel.tp_rank == 0:
                logger.warning(
                    "Kimi-K3.1 DFLASH: using the stock draft forward on all ranks "
                    "(rank %d: %s)",
                    rank,
                    "; ".join(reasons),
                )
            return None
    return local_widths


def _build(model, hf_config, ctx) -> _Draft | dspark._StockDraft:
    original = model.forward
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    widths = _agree_build_plan(parallel, tuple(ctx.widths))
    if widths is None:
        return dspark._StockDraft(original)
    block = _block_size(model)
    runner = DraftRunner(
        tuple(model.layers),
        model.norm.weight,
        widths,
        block,
        parallel.tp_rank,
        parallel.tp_size,
        parallel.tp_group.cpu_group,
        model.norm.weight.device,
        ctx.deadline_s,
    )
    logger.info(
        "monokernel: kimi_k31 DFLASH draft attached (widths %s, %d-row blocks, "
        "5 fused output-convolution + MLP launches)",
        list(widths),
        block,
    )
    return _Draft(model, original, runner)


SPEC = MonoSpec(
    name="kimi_k31_dflash_draft_hip",
    devices={
        "gfx950": DeviceLimits(
            widths=DRAFT_WIDTHS, tp_sizes=(TP,), resident_blocks=BLOCKS
        )
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        attention_backends=frozenset({"triton"}),
        hf_config=DRAFT_CONFIG,
    ),
    numerics=DRAFT_NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,
    config_disable_reasons=_config_disable_reasons,
    tokens_per_request=_block_size,
)
