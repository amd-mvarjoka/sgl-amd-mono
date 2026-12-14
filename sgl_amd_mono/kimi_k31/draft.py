# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 DSpark draft on gfx950: MonoSpec and fused post-attention + MLP forward.

SGLang attaches the draft model through ``install_monokernel_forward`` using the
``DSparkDraftModel`` architecture and exact ``hf_config`` geometry (``hidden_size=7168``,
5 dense Qwen3 layers, ``intermediate_size=14336``, 96/16 heads of dim 64). Any other
``DSparkDraftModel`` checkpoint with different dimensions skips via ``requires.hf_config``
and keeps its normal forward.

Each routed draft step keeps SGLang's attention prefix (``qkv_proj``, QK norm + RoPE,
and the ``triton`` paged/windowed attention kernel) and replaces the remaining 8 launches
per layer (``o_proj``, TP8 AllReduce, ``post_attention_layernorm``, ``gate_up_proj``,
``SiLU * up``, ``down_proj``, TP8 AllReduce, and next layer's ``input_layernorm`` /
final ``model.norm``) with one persistent ``draft_post_mlp`` launch (40 -> 5 launches).

Contract (identical to ``sgl_amd_mono/muse_spark/draft.py`` and ``kimi_k31/wide.py``):
- SGLang's ``install_monokernel_forward`` validates the model once at startup across all
  TP=8 ranks, sets ``model._derived_weight_cache_error`` (weights/modules/hyperparameters
  remain immutable after attach), and dispatches ``_Draft.forward(Plan(key=key), ...)``
  in SPMD lockstep on one GPU-ordered stream per rank for served ``ShapeKey``s.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import os
import struct
import sys
import types
from pathlib import Path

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
from sgl_amd_mono.kimi_k31.gfx950 import draft_post_mlp as dpm

logger = logging.getLogger(__name__)

TP = dpm.TP
NUM_LAYERS = 5

DRAFT_CONFIG = dict(
    model_type="qwen3",
    hidden_size=dpm.H,
    num_hidden_layers=NUM_LAYERS,
    intermediate_size=dpm.I * TP,
    num_attention_heads=96,
    num_key_value_heads=16,
    head_dim=64,
)

# Cover bs = 1..16 across DSpark block sizes / anchor modes (tokens_per_request in 4..8)
DRAFT_WIDTHS = tuple(sorted({t * b for t in (4, 5, 6, 7, 8) for b in range(1, 17)}))

# Measured on 8x MI355X across 5 chained layers (M in {7, 14, 28, 56, 112}):
# cosine >= 0.999819, rel_l2 <= 0.01900 vs PyTorch F.linear, all_reduce and RMSNorm.
DRAFT_NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "draft_post_mlp.hidden.cosine": 0.999,
        "draft_post_mlp.hidden.rel": 0.03,
    },
)

_FORWARD_SIG = inspect.Signature(
    [
        inspect.Parameter("input_ids", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("positions", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("forward_batch", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter(
            "input_embeds", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
        ),
        inspect.Parameter(
            "get_embedding", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=False
        ),
        inspect.Parameter(
            "pp_proxy_tensors", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
        ),
    ]
)


_REF_NO_GRAD_CODE = torch.no_grad()(lambda: None).__code__


def _capture_stock_methods() -> dict[
    tuple[type, str], tuple[object, object, Path, str, str, bool]
]:
    try:
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.layers.linear import (
            MergedColumnParallelLinear,
            QKVParallelLinear,
            RowParallelLinear,
        )
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.models.dflash import (
            DFlashAttention,
            DFlashDecoderLayer,
            DFlashDraftModel,
            DFlashMLP,
        )
        from sglang.srt.models.dspark import DSparkDraftModel
    except Exception:
        return {}
    specs = {
        (DSparkDraftModel, "forward"): (
            DFlashDraftModel.__module__,
            "DFlashDraftModel.forward",
            True,
        ),
        (DFlashDecoderLayer, "forward"): (
            DFlashDecoderLayer.__module__,
            "DFlashDecoderLayer.forward",
            False,
        ),
        (DFlashAttention, "forward"): (
            DFlashAttention.__module__,
            "DFlashAttention.forward",
            False,
        ),
        (DFlashAttention, "apply_attention_output"): (
            DFlashAttention.__module__,
            "DFlashAttention.apply_attention_output",
            False,
        ),
        (DFlashMLP, "forward"): (DFlashMLP.__module__, "DFlashMLP.forward", False),
        (SiluAndMul, "forward"): (
            "sglang.kernels.fused_op",
            "BaseFusedOp.forward",
            False,
        ),
        (RMSNorm, "forward"): (
            "sglang.kernels.fused_op",
            "BaseFusedOp.forward",
            False,
        ),
        (RowParallelLinear, "forward"): (
            RowParallelLinear.__module__,
            "RowParallelLinear.forward",
            False,
        ),
        (MergedColumnParallelLinear, "forward"): (
            MergedColumnParallelLinear.__module__,
            "ColumnParallelLinear.forward",
            False,
        ),
        (QKVParallelLinear, "forward"): (
            QKVParallelLinear.__module__,
            "ColumnParallelLinear.forward",
            False,
        ),
        (UnquantizedLinearMethod, "apply"): (
            UnquantizedLinearMethod.__module__,
            "UnquantizedLinearMethod.apply",
            False,
        ),
    }
    out: dict[tuple[type, str], tuple[object, object, Path, str, str, bool]] = {}
    for (cls, attr), (mod_name, qualname, req_no_grad) in specs.items():
        fn = getattr(cls, attr, None)
        mod = sys.modules.get(mod_name)
        mod_file = getattr(mod, "__file__", None)
        if fn is None or not mod_file:
            return {}
        target_fn = getattr(fn, "__wrapped__", fn) if req_no_grad else fn
        code = getattr(target_fn, "__code__", None)
        if code is None:
            return {}
        out[(cls, attr)] = (
            fn,
            code,
            Path(mod_file).resolve(),
            mod_name,
            qualname,
            req_no_grad,
        )
    return out


_STOCK_CLASS_METHODS: dict[
    tuple[type, str], tuple[object, object, Path, str, str, bool]
] = _capture_stock_methods()
# The SGLang draft sources this module reproduces (``_attn_pre_o_proj``,
# ``_Draft.forward`` and the fused o_proj/post-norm/MLP launch), pinned by
# ``source_digest``. A mismatch keeps the stock draft on every TP rank.
# Update a digest only after checking the upstream diff against the reproduction.
REVIEWED_SOURCES: dict[tuple[str, str, str], str] = {
    ("sglang.srt.models.dflash", "DFlashAttention", "forward"): "12257cbeb8ca1262",
    (
        "sglang.srt.models.dflash",
        "DFlashAttention",
        "apply_attention_output",
    ): "4d9ea2aabf7c7bf1",
    ("sglang.srt.models.dflash", "DFlashMLP", "forward"): "4c922b884dab5c2e",
    ("sglang.srt.models.dflash", "DFlashDecoderLayer", "forward"): "4a88c89a4f06e579",
    ("sglang.srt.models.dflash", "DFlashDraftModel", "forward"): "4ac015579a24f155",
    ("sglang.srt.models.dspark", "DSparkDraftModel", "forward"): "4ac015579a24f155",
}


def source_digest(fn) -> str:
    """Short sha256 of ``fn``'s source (``inspect`` unwraps decorators)."""
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]


def _source_drift_reasons() -> list[str]:
    reasons = []
    for (mod_name, cls_name, attr), want in REVIEWED_SOURCES.items():
        where = f"{mod_name}.{cls_name}.{attr}"
        try:
            got = source_digest(getattr(getattr(sys.modules[mod_name], cls_name), attr))
        except Exception as exc:
            reasons.append(f"{where}: source unavailable ({type(exc).__name__})")
            continue
        if got != want:
            reasons.append(f"{where} source {got} is not the reviewed {want}")
    return reasons


_STOCK_MODULE_CALL = torch.nn.Module.__call__
_STOCK_MODULE_CALL_CODE = getattr(_STOCK_MODULE_CALL, "__code__", None)
_STOCK_MODULE_CALL_IMPL = torch.nn.Module._call_impl
_STOCK_MODULE_CALL_IMPL_CODE = getattr(_STOCK_MODULE_CALL_IMPL, "__code__", None)


def _capture_stock_fused_op_backends() -> dict[type, dict[str, tuple[object, object]]]:
    try:
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.layernorm import RMSNorm
    except Exception:
        return {}
    out: dict[type, dict[str, tuple[object, object]]] = {}
    for cls in (RMSNorm, SiluAndMul):
        mod = sys.modules.get(cls.__module__)
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            return {}
        expected_file = Path(mod_file).resolve()
        entries: dict[str, tuple[object, object]] = {}
        for name in ("forward_aiter", "forward_hip", "forward_cuda", "forward_native"):
            fn = getattr(cls, name, None)
            if fn is not None:
                code = getattr(fn, "__code__", None)
                expected_qual = f"{cls.__qualname__}.{name}"
                if (
                    code is None
                    or hasattr(fn, "__wrapped__")
                    or getattr(fn, "__module__", None) != cls.__module__
                    or getattr(fn, "__qualname__", None) != expected_qual
                    or getattr(code, "co_qualname", None) != expected_qual
                    or Path(code.co_filename).resolve() != expected_file
                ):
                    return {}
                entries[name] = (fn, code)
        if not entries:
            return {}
        out[cls] = entries
    return out


_STOCK_FUSED_OP_BACKENDS: dict[type, dict[str, tuple[object, object]]] = (
    _capture_stock_fused_op_backends()
)

# Pinned statically by test/unit/test_contract.py
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "BuildContext",
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Plan",
        "Requirements",
        "deadline_s",
        "forward_mode",
        "batch_size",
        "tokens_per_request",
        "key",
        "rows",
        "widths",
    ),
    "srt/models/dflash.py": (
        "DFlashAttention",
        "DFlashDecoderLayer",
        "DFlashDraftModel",
        "DFlashMLP",
        "apply_qk_norm",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "forward(get_embedding)",
        "forward(pp_proxy_tensors)",
        "embed_tokens",
        "_embed_cast_dtype",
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
        "qkv_proj",
        "q_norm",
        "k_norm",
        "rotary_emb",
        "o_proj",
        "attn",
        "q_size",
        "kv_size",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "use_table_qk_norm_rope",
        "use_gemma_norm",
        "v_scale",
        "save_kv_cache",
        "attention_sink_bias",
        "gate_up_proj",
        "down_proj",
        "block_size",
    ),
    "srt/models/dspark.py": (
        "DSparkDraftModel",
        "forward_embed",
        "gamma",
        "sample_from_anchor",
    ),
    "srt/layers/activation.py": ("SiluAndMul",),
    "srt/layers/layernorm.py": ("RMSNorm", "variance_epsilon", "weight"),
    "srt/layers/linear.py": (
        "MergedColumnParallelLinear",
        "QKVParallelLinear",
        "RowParallelLinear",
        "bias",
        "quant_method",
        "reduce_results",
        "tp_group",
        "weight",
    ),
    "srt/layers/quantization/unquant.py": ("UnquantizedLinearMethod", "weight"),
    "srt/layers/logits_processor.py": (
        "LogitsProcessorOutput",
        "next_token_logits",
        "hidden_states",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        "get_spec",
        "tp_size",
        "tp_rank",
    ),
    "srt/configs/draft_parallel.py": ("tp_group",),
    "srt/distributed/parallel_state.py": ("cpu_group", "world_size", "ranks"),
    "kernels/fused_op.py": (
        "BaseFusedOp.forward(self)",
        "_forward_method",
        "_resolved_oot_forward",
    ),
    "srt/arg_groups/fields/spec.py": ("speculative_num_draft_tokens",),
    "kernels/ops/attention/table_qk_norm_rope.py": ("table_qk_norm_rope_",),
    "srt/layers/rotary_embedding/base.py": ("cos_sin_cache",),
}


def _ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (aiter sets a read-only one), as the other
    sgl-amd-mono runners do; a writable configured cache is used as is, like the
    kimi_k31 wide launch."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _is_exact_int(value, want: int) -> bool:
    return type(value) is int and value == want


def _is_valid_eps(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        eps = float(value)
        if not math.isfinite(eps):
            return False
        return struct.pack("f", eps) == struct.pack("f", dpm.EPS)
    except (TypeError, ValueError, OverflowError):
        return False


def _is_finite_nonneg_float(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(val) and val >= 0.0


def _tokens_per_request(model) -> int:
    """Rows per request in a DSpark draft forward (``gamma`` if sample_from_anchor else ``gamma + 1``)."""
    from sglang.srt.runtime_context import get_spec

    spec_cfg = get_spec()
    num_draft = getattr(spec_cfg, "speculative_num_draft_tokens", None)
    if num_draft is not None:
        if type(num_draft) is not int:
            raise ValueError(
                f"speculative_num_draft_tokens must be int, got {type(num_draft).__name__}"
            )
        if num_draft > 1:
            gamma = num_draft - 1
        else:
            num_draft = None
    if num_draft is None:
        raw_gamma = getattr(model, "gamma", None)
        if raw_gamma is not None:
            if type(raw_gamma) is not int:
                raise ValueError(
                    f"DSparkDraftModel.gamma must be int, got {type(raw_gamma).__name__}"
                )
            gamma = raw_gamma
        else:
            raw_block = getattr(model, "block_size", None)
            if raw_block is None:
                raise ValueError(
                    "DSparkDraftModel has neither gamma nor block_size configured"
                )
            if type(raw_block) is not int:
                raise ValueError(
                    f"DSparkDraftModel.block_size must be int, got {type(raw_block).__name__}"
                )
            gamma = raw_block
    sample_anchor = getattr(model, "sample_from_anchor", False)
    if type(sample_anchor) is not bool:
        raise ValueError(
            f"DSparkDraftModel.sample_from_anchor must be bool, got {type(sample_anchor).__name__}"
        )
    rows_per_req = gamma if sample_anchor else gamma + 1
    if rows_per_req <= 0:
        raise ValueError(
            f"DSparkDraftModel resolved nonpositive rows_per_request={rows_per_req} "
            f"(gamma={gamma})"
        )
    return rows_per_req


def _check_bf16_tensor(
    t, want: tuple[int, ...], label: str, device: torch.device | None
) -> list[str]:
    if (
        not isinstance(t, torch.Tensor)
        or t.layout != torch.strided
        or t.dtype != torch.bfloat16
        or not t.is_contiguous()
        or tuple(t.shape) != want
    ):
        return [
            f"{label}: got {getattr(t, 'dtype', None)} {tuple(getattr(t, 'shape', ()))}, "
            f"want contiguous bfloat16 {want}"
        ]
    if device is not None and t.device != device:
        return [f"{label}: device {t.device} != runner device {device}"]
    if t.is_neg() or t.is_conj():
        return [f"{label}: lazy negated/conjugated tensor view is not supported"]
    if t.data_ptr() % 16 != 0:
        return [f"{label}: data pointer is not 16-byte aligned"]
    return []


def _is_torch_no_grad_wrapper(fn) -> bool:
    outer_code = getattr(fn, "__code__", None)
    wrapped = getattr(fn, "__wrapped__", None)
    if outer_code is not _REF_NO_GRAD_CODE or wrapped is None:
        return False
    closure = getattr(fn, "__closure__", None) or ()
    has_no_grad = any(
        type(getattr(cell.cell_contents, "__self__", None)) is torch.no_grad
        for cell in closure
    )
    executes_wrapped = any(cell.cell_contents is wrapped for cell in closure)
    return has_no_grad and executes_wrapped


def _is_stock_sglang_method(cls: type, attr: str) -> bool:
    """Verify ``cls.<attr>`` matches the unwrapped stock SGLang implementation."""
    entry = _STOCK_CLASS_METHODS.get((cls, attr))
    if entry is None:
        return False
    stock_fn, stock_code, expected_file, mod_name, qualname, require_no_grad = entry
    cur_fn = getattr(cls, attr, None)
    if cur_fn is not stock_fn:
        return False
    target_fn = cur_fn
    if require_no_grad:
        if not hasattr(cur_fn, "__wrapped__") or not _is_torch_no_grad_wrapper(cur_fn):
            return False
        target_fn = cur_fn.__wrapped__
        if hasattr(target_fn, "__wrapped__"):
            return False
    elif hasattr(cur_fn, "__wrapped__"):
        return False
    code = getattr(target_fn, "__code__", None)
    if code is not stock_code:
        return False
    try:
        src_file = Path(code.co_filename).resolve()
    except OSError:
        return False
    return (
        src_file == expected_file
        and getattr(code, "co_qualname", None) == qualname
        and getattr(target_fn, "__module__", None) == mod_name
        and getattr(target_fn, "__qualname__", None) == qualname
    )


def _is_stock_torch_module_fn(
    fn, expected_ref, expected_code, expected_name: str
) -> bool:
    if fn is not expected_ref or hasattr(fn, "__wrapped__"):
        return False
    code = getattr(fn, "__code__", None)
    return (
        code is not None
        and code is expected_code
        and code.co_name == expected_name
        and code.co_filename.endswith(
            os.path.join("torch", "nn", "modules", "module.py")
        )
    )


def _has_stock_fused_op_backend(mod) -> bool:
    """Verify ``BaseFusedOp`` backend dispatch (``_forward_method`` / OOT) is uncustomized."""
    from sglang.srt.layers.activation import SiluAndMul

    cls = type(mod)
    pinned = _STOCK_FUSED_OP_BACKENDS.get(cls)
    if not pinned:
        return False
    mod_dict = vars(mod)
    if "_resolved_oot_forward" not in mod_dict or mod._resolved_oot_forward is not None:
        return False
    if any(
        name in mod_dict
        for name in ("forward_aiter", "forward_hip", "forward_cuda", "forward_native")
    ):
        return False
    # Every pinned backend method on the class must remain untouched (identity + code).
    for name, (stock_fn, stock_code) in pinned.items():
        cur_fn = getattr(cls, name, None)
        if (
            cur_fn is not stock_fn
            or getattr(cur_fn, "__code__", None) is not stock_code
        ):
            return False
    if "_forward_method" not in mod_dict:
        return False
    fm = mod._forward_method
    if fm is None:
        # SiluAndMul uses BaseFusedOp lazy dispatch (_forward_method=None) across the
        # verified pinned class backends above; RMSNorm always binds _forward_method.
        return cls is SiluAndMul
    if type(fm) is not types.MethodType:
        return False
    fn = getattr(fm, "__func__", None)
    return getattr(fm, "__self__", None) is mod and any(
        fn is stock_fn and getattr(fn, "__code__", None) is stock_code
        for stock_fn, stock_code in pinned.values()
    )


def _forward_sig_matches_stock(fn) -> bool:
    """Verify unwrapped ``DSparkDraftModel.forward`` parameters and defaults match ``_FORWARD_SIG``."""
    body = getattr(fn, "__wrapped__", fn)
    try:
        params = list(inspect.signature(body).parameters.values())
    except (TypeError, ValueError):
        return False
    if not params or params[0].name != "self":
        return False
    got = params[1:]
    want = list(_FORWARD_SIG.parameters.values())
    if len(got) != len(want):
        return False
    return all(
        g.name == w.name and g.kind == w.kind and g.default is w.default
        for g, w in zip(got, want)
    )


def _has_stock_module_call(mod) -> bool:
    """True iff ``mod`` uses stock SGLang/PyTorch forward and call dispatch with no hooks."""
    mod_dict = getattr(mod, "__dict__", ())
    if "forward" in mod_dict or "_call_impl" in mod_dict or "__call__" in mod_dict:
        return False
    if getattr(mod, "_compiled_call_impl", None) is not None:
        return False
    cls = type(mod)
    if isinstance(mod, torch.nn.Module):
        if not _is_stock_torch_module_fn(
            getattr(cls, "__call__", None),
            _STOCK_MODULE_CALL,
            _STOCK_MODULE_CALL_CODE,
            "_wrapped_call_impl",
        ) or not _is_stock_torch_module_fn(
            getattr(cls, "_call_impl", None),
            _STOCK_MODULE_CALL_IMPL,
            _STOCK_MODULE_CALL_IMPL_CODE,
            "_call_impl",
        ):
            return False
    if not _is_stock_sglang_method(cls, "forward"):
        return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    if getattr(torch.nn.modules.module, "_global_forward_hooks", None) or getattr(
        torch.nn.modules.module, "_global_forward_pre_hooks", None
    ):
        return False
    return True


def _linear_tp_size(mod) -> object:
    """Read a parallel linear layer's TP world size from its retained ``tp_group``."""
    if not hasattr(mod, "tp_group"):
        return None
    tp_group = mod.tp_group
    return 1 if tp_group is None else getattr(tp_group, "world_size", None)


def _tp_membership_reasons(layers, runner_group) -> list[str]:
    """The fused launch reduces over the peers of ``runner_group`` (the TP group),
    so every projection it bypasses must be sharded over exactly those ranks, in
    the same order. A size check alone passes an attn_tp or logical group of the
    same size with different members."""
    want = getattr(runner_group, "ranks", None)
    if want is None:
        return ["draft TP group has no rank list"]
    want = list(want)
    reasons = []
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        for label, mod in (
            ("qkv_proj", getattr(attn, "qkv_proj", None)),
            ("o_proj", getattr(attn, "o_proj", None)),
            ("gate_up_proj", getattr(mlp, "gate_up_proj", None)),
            ("down_proj", getattr(mlp, "down_proj", None)),
        ):
            if mod is None:
                continue  # reported by the per-module checks
            got = getattr(getattr(mod, "tp_group", None), "ranks", None)
            if got is None or list(got) != want:
                reasons.append(
                    f"draft layer {i} {label}: tp_group ranks {got} are not the TP "
                    f"group's {want}"
                )
    return reasons


def _check_unquant_linear(
    mod,
    expected_cls,
    unquant_cls,
    want_shape: tuple[int, ...],
    label: str,
    need_reduce: bool,
    device: torch.device | None,
) -> list[str]:
    if mod is None:
        return [f"{label}: module is missing"]
    reasons: list[str] = []
    if type(mod) is not expected_cls:
        reasons.append(
            f"{label}: type {type(mod).__name__} is not {expected_cls.__name__}"
        )
    if not _has_stock_module_call(mod):
        reasons.append(f"{label}: custom forward hook or override is not supported")
    if not hasattr(mod, "bias"):
        reasons.append(f"{label}: bias attribute is missing")
    elif mod.bias is not None:
        reasons.append(f"{label}: bias is not supported")
    if need_reduce and getattr(mod, "reduce_results", False) is not True:
        reasons.append(f"{label}: reduce_results must be True")
    tp_size = _linear_tp_size(mod)
    if not _is_exact_int(tp_size, TP):
        reasons.append(f"{label}: tp_size ({type(tp_size).__name__}) != {TP}")
    qm = getattr(mod, "quant_method", None)
    if (
        type(qm) is not unquant_cls
        or "apply" in getattr(qm, "__dict__", ())
        or not _is_stock_sglang_method(unquant_cls, "apply")
    ):
        reasons.append(
            f"{label}: quant_method {type(qm).__name__} is not stock UnquantizedLinearMethod"
        )
    reasons += _check_bf16_tensor(
        getattr(mod, "weight", None), want_shape, f"{label}.weight", device
    )
    return reasons


def _check_rms_norm(
    norm, rms_cls, label: str, device: torch.device | None
) -> list[str]:
    reasons: list[str] = []
    if type(norm) is not rms_cls:
        reasons.append(f"{label}: type {type(norm).__name__} is not RMSNorm")
        return reasons
    if not _has_stock_module_call(norm):
        reasons.append(f"{label}: custom forward hook or override is not supported")
    elif not _has_stock_fused_op_backend(norm):
        reasons.append(f"{label}: custom fused-op backend is not supported")
    eps = getattr(norm, "variance_epsilon", None)
    if not _is_valid_eps(eps):
        reasons.append(f"{label}: variance_epsilon ({type(eps).__name__}) != {dpm.EPS}")
    reasons += _check_bf16_tensor(
        getattr(norm, "weight", None), (dpm.H,), f"{label}.weight", device
    )
    return reasons


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    reasons: list[str] = []
    for key, want in DRAFT_CONFIG.items():
        got = getattr(hf_config, key, None)
        if type(want) is int:
            if not _is_exact_int(got, want):
                reasons.append(f"draft {key} ({type(got).__name__}) != {want}")
        elif type(want) is str:
            if type(got) is not str or got != want:
                reasons.append(f"draft {key} ({type(got).__name__}) != {want!r}")
    eps = getattr(hf_config, "rms_norm_eps", None)
    if eps is not None and not _is_valid_eps(eps):
        reasons.append(f"draft rms_norm_eps ({type(eps).__name__}) != {dpm.EPS}")
    act = getattr(hf_config, "hidden_act", "silu")
    if type(act) is not str or act != "silu":
        reasons.append(f"draft hidden_act ({type(act).__name__}) != 'silu'")
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.dflash import (
        DFlashAttention,
        DFlashDecoderLayer,
        DFlashMLP,
    )
    from sglang.srt.models.dspark import DSparkDraftModel
    from sglang.srt.runtime_context import get_parallel

    reasons: list[str] = []
    if (
        not _is_stock_sglang_method(DSparkDraftModel, "forward")
        or getattr(type(model), "forward", None) is not DSparkDraftModel.forward
        or not _forward_sig_matches_stock(DSparkDraftModel.forward)
    ):
        reasons.append(
            f"draft model {type(model).__name__}.forward is not stock DSparkDraftModel.forward"
        )
    if "forward" in getattr(model, "__dict__", ()):
        reasons.append("draft model: instance-overridden forward is not supported")
    tp_size = get_parallel().tp_size
    if not _is_exact_int(tp_size, TP):
        reasons.append(
            f"draft TP ({type(tp_size).__name__}): kimi_k31_dspark_draft requires TP {TP}"
        )
    raw_layers = getattr(model, "layers", None)
    try:
        layers = None if raw_layers is None else tuple(raw_layers)
    except TypeError:
        layers = None
    if layers is None or len(layers) != NUM_LAYERS:
        reasons.append(
            f"draft layer count {0 if layers is None else len(layers)} != {NUM_LAYERS}"
        )
        return reasons
    reasons += _tp_membership_reasons(layers, getattr(get_parallel(), "tp_group", None))

    norm = getattr(model, "norm", None)
    norm_w = getattr(norm, "weight", None)
    device: torch.device | None = None
    if isinstance(norm_w, torch.Tensor):
        if norm_w.device.type != "cuda" or norm_w.device.index is None:
            reasons.append(
                f"draft model.norm.weight: device {norm_w.device} is not an indexed GPU device"
            )
        else:
            device = norm_w.device
    reasons += _check_rms_norm(norm, RMSNorm, "draft model.norm", device)

    kv_local = (DRAFT_CONFIG["num_key_value_heads"] // TP) * DRAFT_CONFIG["head_dim"]
    qkv_rows = dpm.KO + 2 * kv_local
    want_heads = DRAFT_CONFIG["num_attention_heads"] // TP
    want_kv_heads = DRAFT_CONFIG["num_key_value_heads"] // TP
    hd = DRAFT_CONFIG["head_dim"]

    for i, layer in enumerate(layers):
        if type(layer) is not DFlashDecoderLayer:
            reasons.append(
                f"draft layer {i}: type {type(layer).__name__} is not DFlashDecoderLayer"
            )
        elif not _has_stock_module_call(layer):
            reasons.append(
                f"draft layer {i}: custom forward hook or override is not supported"
            )
        if getattr(layer, "attention_conv", None) is not None:
            reasons.append(f"draft layer {i}: attention_conv is not supported")
        if getattr(layer, "mlp_conv", None) is not None:
            reasons.append(f"draft layer {i}: mlp_conv is not supported")
        if getattr(layer, "post_self_attn_layernorm", None) is not None:
            reasons.append(
                f"draft layer {i}: post_self_attn_layernorm is not supported"
            )
        if getattr(layer, "post_feedforward_layernorm", None) is not None:
            reasons.append(
                f"draft layer {i}: post_feedforward_layernorm is not supported"
            )
        reasons += _check_rms_norm(
            getattr(layer, "input_layernorm", None),
            RMSNorm,
            f"draft layer {i} input_layernorm",
            device,
        )
        reasons += _check_rms_norm(
            getattr(layer, "post_attention_layernorm", None),
            RMSNorm,
            f"draft layer {i} post_attention_layernorm",
            device,
        )
        attn = getattr(layer, "self_attn", None)
        if type(attn) is not DFlashAttention:
            reasons.append(
                f"draft layer {i}: self_attn {type(attn).__name__} is not DFlashAttention"
            )
            continue
        if not _has_stock_module_call(attn):
            reasons.append(
                f"draft layer {i}: self_attn custom forward hook or override is not supported"
            )
        if "apply_attention_output" in getattr(
            attn, "__dict__", ()
        ) or not _is_stock_sglang_method(DFlashAttention, "apply_attention_output"):
            reasons.append(
                f"draft layer {i}: self_attn.apply_attention_output override is not supported"
            )
        raw_save_kv = getattr(attn, "save_kv_cache", None)
        if type(raw_save_kv) is not bool:
            reasons.append(
                f"draft layer {i}: self_attn.save_kv_cache must be a Python bool"
            )
        save_kv = raw_save_kv if type(raw_save_kv) is bool else True
        if not _is_exact_int(getattr(attn, "q_size", None), dpm.KO):
            reasons.append(f"draft layer {i}: self_attn.q_size != {dpm.KO}")
        if not _is_exact_int(getattr(attn, "kv_size", None), kv_local):
            reasons.append(f"draft layer {i}: self_attn.kv_size != {kv_local}")
        if not _is_exact_int(
            getattr(attn, "num_heads", None), want_heads
        ) or not _is_exact_int(getattr(attn, "num_kv_heads", None), want_kv_heads):
            reasons.append(
                f"draft layer {i}: local heads do not match {want_heads}/{want_kv_heads} (TP{TP})"
            )
        if not _is_exact_int(getattr(attn, "head_dim", None), hd):
            reasons.append(f"draft layer {i}: head_dim != {hd}")
        inner_attn = getattr(attn, "attn", None)
        if not callable(inner_attn):
            reasons.append(
                f"draft layer {i}: self_attn.attn is missing or not callable"
            )
        else:
            try:
                target_fn = (
                    inner_attn.forward
                    if isinstance(inner_attn, torch.nn.Module)
                    else inner_attn
                )
                bind_kw = {} if save_kv else {"save_kv_cache": False}
                inspect.signature(target_fn).bind(None, None, None, None, **bind_kw)
            except (TypeError, ValueError):
                reasons.append(
                    f"draft layer {i}: self_attn.attn signature incompatible with save_kv_cache={save_kv}"
                )
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        rotary = getattr(attn, "rotary_emb", None)
        raw_table = getattr(attn, "use_table_qk_norm_rope", None)
        if type(raw_table) is not bool:
            reasons.append(
                f"draft layer {i}: self_attn.use_table_qk_norm_rope must be a Python bool"
            )
        if type(getattr(attn, "use_gemma_norm", None)) is not bool:
            reasons.append(
                f"draft layer {i}: self_attn.use_gemma_norm must be a Python bool"
            )
        if q_norm is None or k_norm is None or rotary is None:
            reasons.append(
                f"draft layer {i}: self_attn q_norm/k_norm/rotary_emb is missing"
            )
        else:
            if not callable(q_norm) or not callable(k_norm) or not callable(rotary):
                reasons.append(
                    f"draft layer {i}: self_attn q_norm/k_norm/rotary_emb must be callable"
                )
            if raw_table is True:
                reasons += _check_bf16_tensor(
                    getattr(q_norm, "weight", None),
                    (hd,),
                    f"draft layer {i} self_attn.q_norm.weight",
                    device,
                )
                reasons += _check_bf16_tensor(
                    getattr(k_norm, "weight", None),
                    (hd,),
                    f"draft layer {i} self_attn.k_norm.weight",
                    device,
                )
                if not _is_finite_nonneg_float(
                    getattr(q_norm, "variance_epsilon", None)
                ):
                    reasons.append(
                        f"draft layer {i}: self_attn.q_norm.variance_epsilon is missing or invalid"
                    )
                cs = getattr(rotary, "cos_sin_cache", None)
                if (
                    not isinstance(cs, torch.Tensor)
                    or cs.layout != torch.strided
                    or cs.dtype != torch.float32
                    or not cs.is_contiguous()
                    or cs.ndim != 2
                    or cs.shape[0] <= 0
                    or cs.shape[1] != hd
                    or (device is not None and cs.device != device)
                ):
                    reasons.append(
                        f"draft layer {i}: rotary_emb.cos_sin_cache must be non-empty contiguous fp32 [*, {hd}] on {device}"
                    )
        if getattr(attn, "v_scale", None) is not None:
            reasons.append(f"draft layer {i}: v_scale is not supported")
        if getattr(attn, "attention_sink_bias", None) is not None:
            reasons.append(f"draft layer {i}: attention_sink_bias is not supported")
        reasons += _check_unquant_linear(
            getattr(attn, "qkv_proj", None),
            QKVParallelLinear,
            UnquantizedLinearMethod,
            (qkv_rows, dpm.H),
            f"draft layer {i} qkv_proj",
            need_reduce=False,
            device=device,
        )
        reasons += _check_unquant_linear(
            getattr(attn, "o_proj", None),
            RowParallelLinear,
            UnquantizedLinearMethod,
            (dpm.H, dpm.KO),
            f"draft layer {i} o_proj",
            need_reduce=True,
            device=device,
        )
        mlp = getattr(layer, "mlp", None)
        if type(mlp) is not DFlashMLP:
            reasons.append(
                f"draft layer {i}: mlp {type(mlp).__name__} is not DFlashMLP"
            )
            continue
        if not _has_stock_module_call(mlp):
            reasons.append(
                f"draft layer {i}: mlp custom forward hook or override is not supported"
            )
        if type(getattr(mlp, "act_fn", None)) is not SiluAndMul:
            reasons.append(
                f"draft layer {i}: mlp.act_fn {type(getattr(mlp, 'act_fn', None)).__name__} is not SiluAndMul"
            )
        elif not _has_stock_module_call(mlp.act_fn):
            reasons.append(
                f"draft layer {i}: mlp.act_fn custom forward hook or override is not supported"
            )
        elif not _has_stock_fused_op_backend(mlp.act_fn):
            reasons.append(
                f"draft layer {i}: mlp.act_fn custom fused-op backend is not supported"
            )
        reasons += _check_unquant_linear(
            getattr(mlp, "gate_up_proj", None),
            MergedColumnParallelLinear,
            UnquantizedLinearMethod,
            (dpm.GU, dpm.H),
            f"draft layer {i} gate_up_proj",
            need_reduce=False,
            device=device,
        )
        reasons += _check_unquant_linear(
            getattr(mlp, "down_proj", None),
            RowParallelLinear,
            UnquantizedLinearMethod,
            (dpm.H, dpm.I),
            f"draft layer {i} down_proj",
            need_reduce=True,
            device=device,
        )
    return reasons


def _attn_pre_o_proj(attn, positions, hidden_states, forward_batch) -> torch.Tensor:
    """Run ``DFlashAttention`` up to (excluding) ``o_proj``, returning local ``[m, KO]``."""
    qkv, _ = attn.qkv_proj(hidden_states)
    if attn.use_table_qk_norm_rope and qkv.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_

        kv_out = (
            qkv.new_empty((qkv.shape[0], attn.kv_size)),
            qkv.new_empty((qkv.shape[0], attn.kv_size)),
        )
        q = qkv.new_empty((qkv.shape[0], attn.q_size))
        table_qk_norm_rope_(
            qkv,
            positions,
            attn.q_norm.weight,
            attn.k_norm.weight,
            attn.rotary_emb.cos_sin_cache,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            attn.q_norm.variance_epsilon,
            kv_out=kv_out,
            q_out=q,
        )
        k, v = kv_out
    else:
        from sglang.srt.models.dflash import apply_qk_norm

        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q, k = apply_qk_norm(
            q,
            k,
            attn.q_norm,
            attn.k_norm,
            attn.head_dim,
            allow_inplace=not attn.use_gemma_norm,
        )
        q, k = attn.rotary_emb(positions, q, k)
    kwargs = {} if attn.save_kv_cache else {"save_kv_cache": False}
    return attn.attn(q, k, v, forward_batch, **kwargs)


def _ensure_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Return a 16-byte aligned, materialized contiguous tensor (resolves lazy neg/conj)."""
    if tensor.is_neg() or tensor.is_conj():
        tensor = tensor.resolve_neg().resolve_conj()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.data_ptr() % 16 != 0:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    return tensor


def _collective_check(ok: bool, err: str, npes: int, cpu_group, stage: str) -> None:
    """Exchange per-rank status across TP ranks so a local setup error never strands peers."""
    if npes <= 1 or cpu_group is None:
        if not ok:
            raise RuntimeError(f"kimi_k31 draft {stage}: {err}")
        return
    results: list[tuple[bool, str] | None] = [None] * npes
    dist.all_gather_object(results, (ok, err), group=cpu_group)
    failures = [
        f"rank {r}: {msg}"
        for r, item in enumerate(results)
        if item is None or not item[0]
        for msg in (["missing status"] if item is None else [item[1]])
    ]
    if failures:
        raise RuntimeError(f"kimi_k31 draft {stage} failed: " + "; ".join(failures))


class DraftRunner:
    """Per-rank FlyDSL runner for the 5 fused ``draft_post_mlp`` layer launches."""

    def __init__(
        self,
        layers,
        w_final: torch.Tensor,
        widths: tuple[int, ...],
        rank: int,
        npes: int,
        cpu_group,
        device,
        deadline_s: float,
    ):
        self.rank = rank
        self.npes = npes
        self.device = torch.device(device)
        prep_ok, prep_err = True, ""
        try:
            _ensure_writable_flydsl_cache()
            if self.device.type != "cuda" or self.device.index is None:
                raise ValueError(
                    f"DraftRunner requires an indexed GPU device, got {self.device}"
                )
            with torch.cuda.device(self.device):
                _ = torch.cuda.current_stream(device=self.device)
            self.widths = frozenset(widths)
            self.fault_site, self.fault_after = guard.fault_injection(rank) or (0, 0)
            self.max_w = max(widths)
            self.views = [
                {
                    "w_o": layers[i].self_attn.o_proj.weight,
                    "w_post": layers[i].post_attention_layernorm.weight,
                    "w_gu": layers[i].mlp.gate_up_proj.weight,
                    "w_down": layers[i].mlp.down_proj.weight,
                    "w_next": (
                        layers[i + 1].input_layernorm.weight
                        if i + 1 < len(layers)
                        else w_final
                    ),
                }
                for i in range(len(layers))
            ]
            # Fixed max-capacity layout ensures every flag region sits at the exact same
            # disjoint byte address across all widths <= max_w.
            cap_plan = dpm.plan(self.max_w, layout_m=self.max_w)
            self.max_half = cap_plan.peer_offsets[1]
            max_scratch = cap_plan.scratch_bytes()
        except Exception as exc:
            prep_ok, prep_err = False, str(exc)
        _collective_check(prep_ok, prep_err, npes, cpu_group, "pre-init")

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
                        dpm.counters(w), dtype=torch.int32, device=self.device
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

                self.res_buf = (
                    torch.empty(
                        (self.max_w, dpm.SL), dtype=torch.bfloat16, device=self.device
                    ),
                    torch.empty(
                        (self.max_w, dpm.SL), dtype=torch.bfloat16, device=self.device
                    ),
                )
                self.h_buf = (
                    torch.empty(
                        (self.max_w, dpm.H), dtype=torch.bfloat16, device=self.device
                    ),
                    torch.empty(
                        (self.max_w, dpm.H), dtype=torch.bfloat16, device=self.device
                    ),
                )
                # Ensure local zeroing completes on every rank before any peer can write.
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                alloc_ok, alloc_err = False, str(exc)
        _collective_check(alloc_ok, alloc_err, npes, cpu_group, "buffer-init")

        self._kernels: dict[int, object] = {}
        compile_ok, compile_err = True, ""
        try:
            ordered = list(widths)
            start = len(ordered) * rank // max(npes, 1)
            with torch.cuda.device(self.device):
                for w in ordered[start:] + ordered[:start]:
                    compile_only(self.kernel(w))
        except Exception as exc:
            compile_ok, compile_err = False, str(exc)
        _collective_check(compile_ok, compile_err, npes, cpu_group, "kernel-compile")

    def kernel(self, rows: int):
        if rows not in self._kernels:
            self._kernels[rows], _ = dpm.build_draft_post_mlp(
                rows,
                launches=NUM_LAYERS,
                eps=dpm.EPS,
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
        res0: torch.Tensor,
        stream,
    ) -> torch.Tensor:
        if (
            not isinstance(attn_out, torch.Tensor)
            or attn_out.layout != torch.strided
            or attn_out.device != self.device
            or attn_out.dtype != torch.bfloat16
            or tuple(attn_out.shape) != (rows, dpm.KO)
        ):
            raise RuntimeError(
                f"kimi_k31 draft layer {layer_i}: unexpected attn_out "
                f"{getattr(attn_out, 'dtype', None)} {tuple(getattr(attn_out, 'shape', ()))} "
                f"on {getattr(attn_out, 'device', None)}, want bfloat16 {(rows, dpm.KO)} on {self.device}"
            )
        attn_out = _ensure_aligned_contiguous(attn_out)

        if layer_i == 0:
            if (
                not isinstance(res0, torch.Tensor)
                or res0.layout != torch.strided
                or res0.device != self.device
                or res0.dtype != torch.bfloat16
                or tuple(res0.shape) != (rows, dpm.H)
            ):
                raise RuntimeError(
                    f"kimi_k31 draft layer 0: unexpected res0 "
                    f"{getattr(res0, 'dtype', None)} {tuple(getattr(res0, 'shape', ()))} "
                    f"on {getattr(res0, 'device', None)}, want bfloat16 {(rows, dpm.H)} on {self.device}"
                )
            res_owner = _ensure_aligned_contiguous(res0)
            res_byte_off = 2 * self.rank * dpm.SL
            res_stride = dpm.H
        else:
            res_owner = self.res_buf[(layer_i - 1) % 2]
            res_byte_off = 0
            res_stride = dpm.SL

        res_out = self.res_buf[layer_i % 2]
        if layer_i == NUM_LAYERS - 1:
            # Not h_buf: an eager forward's result stays valid across later forwards.
            # Under graph replay this is the captured output, which (like every
            # graph output) the next replay overwrites.
            h_out = torch.empty((rows, dpm.H), dtype=torch.bfloat16, device=self.device)
        else:
            h_out = self.h_buf[layer_i % 2][:rows]

        v = self.views[layer_i]
        self.kernel(rows)(
            attn_out.data_ptr(),
            v["w_o"].data_ptr(),
            res_owner.data_ptr() + res_byte_off,
            res_stride,
            v["w_post"].data_ptr(),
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
    """Installed forward for Kimi-K3.1's ``DSparkDraftModel``."""

    def __init__(
        self,
        model,
        original,
        runner: DraftRunner,
        layers: tuple | None = None,
    ):
        self.model = model
        self.original = original
        self.runner = runner
        self._layers = tuple(model.layers) if layers is None else tuple(layers)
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

        try:
            bound = _FORWARD_SIG.bind(*args, **kwargs)
        except TypeError:
            return self.original(*args, **kwargs)
        bound.apply_defaults()
        if (
            bound.arguments["get_embedding"] is not False
            or bound.arguments["pp_proxy_tensors"] is not None
        ):
            return self.original(*args, **kwargs)

        # SGLang routes only keys of supported widths, so these fall back only when
        # called outside its dispatch; every rank sees the same key and agrees.
        plan_key = getattr(plan, "key", None)
        if plan_key is None or int(plan_key.rows) not in self.runner.widths:
            return self.original(*args, **kwargs)
        expected_rows = int(plan_key.rows)

        input_ids = bound.arguments["input_ids"]
        positions = bound.arguments["positions"]
        forward_batch = bound.arguments["forward_batch"]
        input_embeds = bound.arguments["input_embeds"]

        embed_fn = None
        if input_embeds is None:
            embed_tokens = getattr(self.model, "embed_tokens", None)
            forward_embed = getattr(self.model, "forward_embed", None)
            if callable(embed_tokens):
                embed_fn = embed_tokens
            elif callable(forward_embed):
                embed_fn = forward_embed
            else:
                return self.original(*args, **kwargs)

        with torch.cuda.device(self.runner.device), torch.no_grad():
            if embed_fn is not None:
                input_embeds = embed_fn(input_ids)
            cast_dtype = self.model._embed_cast_dtype
            if cast_dtype is not None and isinstance(input_embeds, torch.Tensor):
                input_embeds = input_embeds.to(cast_dtype)
            if (
                not isinstance(input_embeds, torch.Tensor)
                or input_embeds.layout != torch.strided
                or input_embeds.ndim != 2
                or input_embeds.numel() == 0
                or input_embeds.dtype != torch.bfloat16
                or input_embeds.device != self.runner.device
            ):
                raise RuntimeError(
                    f"kimi_k31 draft expected dense bfloat16 [rows, {dpm.H}] embeddings on "
                    f"{self.runner.device}, got {getattr(input_embeds, 'dtype', None)} "
                    f"{tuple(getattr(input_embeds, 'shape', ()))}"
                )
            rows, hidden_dim = int(input_embeds.shape[0]), int(input_embeds.shape[1])
            # The key's rows are input_ids' rows, so a mismatch is a caller bug.
            if rows != expected_rows or hidden_dim != dpm.H:
                raise RuntimeError(
                    f"kimi_k31 draft embedding shape {(rows, hidden_dim)} does not match "
                    f"the routed plan's {(expected_rows, dpm.H)}"
                )

            stream = torch.cuda.current_stream(device=self.runner.device)
            res0 = _ensure_aligned_contiguous(input_embeds)
            hidden = self._layers[0].input_layernorm(res0)
            self.runner.begin_step()
            for i, layer in enumerate(self._layers):
                attn_out = _attn_pre_o_proj(
                    layer.self_attn, positions, hidden, forward_batch
                )
                hidden = self.runner.launch_layer(i, rows, attn_out, res0, stream)
            self._report_capture(plan_key)
        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=hidden,
        )


class _StockDraft:
    def __init__(self, original):
        self.original = original

    def forward(self, plan, *args, **kwargs):
        return self.original(*args, **kwargs)


def _agree_build_plan(parallel, widths: tuple[int, ...]) -> tuple[int, ...] | None:
    """Agree on nonempty widths, or return None for stock drafting on source drift."""
    local_widths = tuple(sorted(set(widths)))
    raw_tp = getattr(parallel, "tp_size", None)
    cpu_group = getattr(getattr(parallel, "tp_group", None), "cpu_group", None)
    if not _is_exact_int(raw_tp, TP):
        raise RuntimeError(f"kimi_k31 draft requires TP={TP}, got {raw_tp!r}")
    if cpu_group is None:
        raise RuntimeError(
            f"kimi_k31 draft requires tp_group.cpu_group for TP={TP} collective setup"
        )
    votes: list[tuple[tuple[int, ...], list[str]] | None] = [None] * TP
    local_vote = (local_widths, _source_drift_reasons())
    dist.all_gather_object(votes, local_vote, group=cpu_group)
    if any(vote is None for vote in votes):
        raise RuntimeError(f"kimi_k31 draft received incomplete build votes: {votes}")
    if any(rank_widths != local_widths for rank_widths, _ in votes):
        raise RuntimeError(f"kimi_k31 draft ranks disagree on build plan: {votes}")
    if not local_widths:
        raise RuntimeError("kimi_k31 draft build received empty widths")
    for rank, (_, reasons) in enumerate(votes):
        if not reasons:
            continue
        if parallel.tp_rank == 0:
            logger.warning(
                "Kimi-K3.1 DSpark: using the stock draft forward on all ranks "
                "(rank %d: %s). The fused draft requires SGLang 2bff9ed863 or "
                "later with matching sources. Set SGLANG_AMD_MONO_K31_DRAFT=0 "
                "to disable only the draft monokernel.",
                rank,
                "; ".join(reasons),
            )
        return None
    return local_widths


def _build(model, hf_config, ctx) -> _Draft | _StockDraft:
    # Preserve the currently bound forward callable (including any instance wrapper).
    original = model.forward
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    agreed_widths = _agree_build_plan(parallel, tuple(ctx.widths))
    if agreed_widths is None:
        return _StockDraft(original)
    layers_tuple = tuple(model.layers)
    runner = DraftRunner(
        layers_tuple,
        model.norm.weight,
        agreed_widths,
        parallel.tp_rank,
        parallel.tp_size,
        parallel.tp_group.cpu_group,
        model.norm.weight.device,
        ctx.deadline_s,
    )
    logger.info(
        "monokernel: kimi_k31 DSpark draft attached (widths=%s, 5x fused post_attn+mlp+norm)",
        list(agreed_widths),
    )
    return _Draft(model, original, runner, layers=layers_tuple)


SPEC = MonoSpec(
    name="kimi_k31_dspark_draft_hip",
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
    tokens_per_request=_tokens_per_request,
)
