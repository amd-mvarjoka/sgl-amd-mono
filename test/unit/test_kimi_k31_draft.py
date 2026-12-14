# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi-K3.1 DSpark draft monokernel spec, plan, and forward wiring."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import sgl_amd_mono
from sgl_amd_mono.kimi_k31 import draft
from sgl_amd_mono.kimi_k31.gfx950 import draft_post_mlp as dpm


@pytest.mark.parametrize("m", [1, 7, 14, 16, 17, 28, 32, 33, 56, 64, 65, 112, 128])
def test_plan_and_counters_valid(m):
    pl = dpm.plan(m)
    offs, half = pl.peer_offsets
    soffs, sbytes = pl.scratch_offsets
    assert half > 0
    assert sbytes > 0
    assert {
        "rs1",
        "fl1",
        "xs1",
        "ag1",
        "agf1",
        "rs2",
        "fl2",
        "xs2",
        "ag2",
        "agf2",
    } <= set(offs)
    assert {
        "acc_o",
        "res1",
        "pdone1",
        "gu_part",
        "gu_done",
        "act",
        "act_done",
        "acc_d",
        "pdone2",
    } <= set(soffs)
    assert dpm.counters(m) > 0


def test_fixed_layout_offsets_disjoint_across_widths():
    cap = 112
    ref = dpm.plan(cap, layout_m=cap)

    def _assert_disjoint(pl, is_peer: bool):
        offs, total = pl.peer_offsets if is_peer else pl.scratch_offsets
        intervals = sorted(
            (offs[r.name], offs[r.name] + r.nbytes, r.name)
            for r in pl.regions
            if r.peer == is_peer
        )
        assert intervals
        assert all(0 <= start <= end <= total for start, end, _ in intervals)
        for (_, end_a, name_a), (start_b, _, name_b) in zip(intervals, intervals[1:]):
            assert end_a <= start_b, (
                f"overlap: {name_a} ends {end_a} > {name_b} starts {start_b}"
            )

    for m in (7, 14, 21, 28, 35, 42, 49, 56, 84, 112):
        pl = dpm.plan(m, layout_m=cap)
        assert pl.peer_offsets == ref.peer_offsets
        assert pl.scratch_offsets == ref.scratch_offsets
        assert pl.peer_bytes() == ref.peer_bytes()
        assert pl.scratch_bytes() == ref.scratch_bytes()
        _assert_disjoint(pl, is_peer=True)
        _assert_disjoint(pl, is_peer=False)


@pytest.mark.parametrize("bad_m", [0, -1, dpm.MAX_M + 1, True])
def test_plan_rejects_out_of_range(bad_m):
    with pytest.raises(ValueError):
        dpm.plan(bad_m)


def test_plan_rejects_bad_layout_m():
    with pytest.raises(ValueError):
        dpm.plan(7, layout_m=-1)
    with pytest.raises(ValueError):
        dpm.plan(7, layout_m=dpm.MAX_M + 1)


def test_build_validates_before_cache_and_normalization():
    with pytest.raises(ValueError):
        dpm.build_draft_post_mlp(7, layout_m=-1)
    with pytest.raises(ValueError):
        dpm.build_draft_post_mlp(True)
    fake_key = (1, 5, float(dpm.EPS), 1, 0, 0)
    saved = dpm._BUILDS.get(fake_key)
    dpm._BUILDS[fake_key] = (object(), object())
    try:
        with pytest.raises(ValueError):
            dpm.build_draft_post_mlp(True)
        with pytest.raises(ValueError):
            dpm.build_draft_post_mlp(1, layout_m=True)
    finally:
        if saved is None:
            dpm._BUILDS.pop(fake_key, None)
        else:
            dpm._BUILDS[fake_key] = saved


def test_draft_widths_cover_dspark_buckets():
    expected = tuple(sorted({t * b for t in (4, 5, 6, 7, 8) for b in range(1, 17)}))
    assert draft.DRAFT_WIDTHS == expected
    assert all(1 <= w <= dpm.MAX_M for w in draft.DRAFT_WIDTHS)
    assert ("DSparkDraftModel", None) in sgl_amd_mono.SPECS
    assert (
        sgl_amd_mono.SPECS[("DSparkDraftModel", None)]
        == "sgl_amd_mono.kimi_k31.draft:SPEC"
    )


def test_config_disable_reasons():
    good_cfg = SimpleNamespace(
        **draft.DRAFT_CONFIG, rms_norm_eps=1e-5, hidden_act="silu"
    )
    assert draft._config_disable_reasons(None, good_cfg) == []

    for bad_eps in (1e-6, 1.00000005e-5, float("nan"), float("inf"), "bad", 10**400):
        cfg = SimpleNamespace(
            **draft.DRAFT_CONFIG, rms_norm_eps=bad_eps, hidden_act="silu"
        )
        assert any(
            "rms_norm_eps" in r for r in draft._config_disable_reasons(None, cfg)
        )
    assert draft._is_valid_eps(torch.tensor(dpm.EPS)) is False
    if torch.cuda.is_available():
        assert draft._is_valid_eps(torch.tensor(dpm.EPS, device="cuda:0")) is False

    bad_act = SimpleNamespace(
        **draft.DRAFT_CONFIG, rms_norm_eps=1e-5, hidden_act="gelu"
    )
    assert any("hidden_act" in r for r in draft._config_disable_reasons(None, bad_act))

    for bad_h_val in (4096, 7168.0, torch.tensor([7168, 7168])):
        cfg_h = SimpleNamespace(
            **{**draft.DRAFT_CONFIG, "hidden_size": bad_h_val},
            rms_norm_eps=1e-5,
            hidden_act="silu",
        )
        assert any(
            "hidden_size" in r for r in draft._config_disable_reasons(None, cfg_h)
        )


def test_tokens_per_request():
    model_anchor = SimpleNamespace(gamma=7, sample_from_anchor=True)
    model_no_anchor = SimpleNamespace(block_size=7, sample_from_anchor=False)
    model_empty = SimpleNamespace(sample_from_anchor=True)

    with patch(
        "sglang.srt.runtime_context.get_spec",
        return_value=SimpleNamespace(speculative_num_draft_tokens=8),
    ):
        assert draft._tokens_per_request(model_anchor) == 7
        assert draft._tokens_per_request(model_no_anchor) == 8
        with pytest.raises(ValueError, match="must be bool"):
            draft._tokens_per_request(
                SimpleNamespace(gamma=7, sample_from_anchor=torch.tensor([True, False]))
            )

    with patch(
        "sglang.srt.runtime_context.get_spec",
        return_value=SimpleNamespace(speculative_num_draft_tokens=6.5),
    ):
        with pytest.raises(ValueError, match="must be int"):
            draft._tokens_per_request(model_anchor)

    with patch(
        "sglang.srt.runtime_context.get_spec",
        return_value=SimpleNamespace(speculative_num_draft_tokens=None),
    ):
        assert draft._tokens_per_request(model_anchor) == 7
        assert draft._tokens_per_request(model_no_anchor) == 8
        with pytest.raises(ValueError):
            draft._tokens_per_request(model_empty)
        with pytest.raises(ValueError):
            draft._tokens_per_request(SimpleNamespace(gamma=0, sample_from_anchor=True))


# The draft's TP group; the fake model's projections are sharded over it.
_TP_GROUP = SimpleNamespace(world_size=draft.TP, ranks=list(range(draft.TP)))


class _ConformingInnerAttn(torch.nn.Module):
    def forward(self, q, k, v, forward_batch, **kwargs):
        return q


class _ConformingNorm(torch.nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x):
        return x


class _ConformingRotary(torch.nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.cos_sin_cache = torch.ones(16, 64, device=device)

    def forward(self, positions, q, k):
        return q, k


def _make_fake_model(device: torch.device):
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

    def mk_norm(dim: int = dpm.H):
        norm = object.__new__(RMSNorm)
        torch.nn.Module.__init__(norm)
        norm.variance_epsilon = dpm.EPS
        norm.weight = torch.ones(dim, dtype=torch.bfloat16, device=device)
        norm._forward_method = RMSNorm.forward_aiter.__get__(norm, RMSNorm)
        norm._resolved_oot_forward = None
        return norm

    def mk_lin(cls, shape, reduce_results=True):
        lin = object.__new__(cls)
        torch.nn.Module.__init__(lin)
        lin.weight = torch.empty(shape, dtype=torch.bfloat16, device=device)
        lin.bias = None
        lin.reduce_results = reduce_results
        lin.tp_group = _TP_GROUP
        lin.quant_method = UnquantizedLinearMethod()
        return lin

    layers = []
    for _ in range(draft.NUM_LAYERS):
        attn = object.__new__(DFlashAttention)
        torch.nn.Module.__init__(attn)
        attn.v_scale = None
        attn.attention_sink_bias = None
        attn.num_heads = 12
        attn.num_kv_heads = 2
        attn.head_dim = 64
        attn.q_size = dpm.KO
        attn.kv_size = 128
        attn.save_kv_cache = True
        attn.use_table_qk_norm_rope = True
        attn.use_gemma_norm = False
        attn.q_norm = mk_norm(64)
        attn.k_norm = mk_norm(64)
        attn.rotary_emb = _ConformingRotary(device)
        attn.attn = _ConformingInnerAttn()
        attn.qkv_proj = mk_lin(QKVParallelLinear, (1024, dpm.H), reduce_results=False)
        attn.o_proj = mk_lin(RowParallelLinear, (dpm.H, dpm.KO), reduce_results=True)

        mlp = object.__new__(DFlashMLP)
        torch.nn.Module.__init__(mlp)
        mlp.act_fn = object.__new__(SiluAndMul)
        torch.nn.Module.__init__(mlp.act_fn)
        mlp.act_fn._forward_method = None
        mlp.act_fn._resolved_oot_forward = None
        mlp.gate_up_proj = mk_lin(
            MergedColumnParallelLinear, (dpm.GU, dpm.H), reduce_results=False
        )
        mlp.down_proj = mk_lin(RowParallelLinear, (dpm.H, dpm.I), reduce_results=True)

        layer = object.__new__(DFlashDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.attention_conv = None
        layer.mlp_conv = None
        layer.post_self_attn_layernorm = None
        layer.post_feedforward_layernorm = None
        layer.input_layernorm = mk_norm()
        layer.post_attention_layernorm = mk_norm()
        layer.self_attn = attn
        layer.mlp = mlp
        layers.append(layer)
    model = object.__new__(DSparkDraftModel)
    torch.nn.Module.__init__(model)
    model.layers = torch.nn.ModuleList(layers)
    model.norm = mk_norm()
    model.embed_tokens = None
    return model


def test_model_disable_reasons_rejects_cpu():
    cpu_model = _make_fake_model(torch.device("cpu"))
    cfg = SimpleNamespace(**draft.DRAFT_CONFIG)
    with patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(tp_size=8, tp_group=_TP_GROUP),
    ):
        reasons = draft._model_disable_reasons(cpu_model, cfg, {})
        assert any("indexed GPU device" in r for r in reasons)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_model_disable_reasons_gpu():
    cfg = SimpleNamespace(**draft.DRAFT_CONFIG)
    dev = torch.device("cuda", 0)
    model = _make_fake_model(dev)
    with patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(tp_size=8, tp_group=_TP_GROUP),
    ):
        assert draft._model_disable_reasons(model, cfg, {}) == []

        # A projection sharded over a different group of the same size is rejected:
        # the fused reduce would sum the wrong shards
        o_proj = model.layers[2].self_attn.o_proj
        for other in (
            SimpleNamespace(world_size=draft.TP, ranks=list(range(8, 16))),
            SimpleNamespace(world_size=draft.TP, ranks=[1, 0, 2, 3, 4, 5, 6, 7]),
            SimpleNamespace(world_size=draft.TP),  # logical group, no communicator
        ):
            o_proj.tp_group = other
            assert any(
                "draft layer 2 o_proj: tp_group ranks" in r
                for r in draft._model_disable_reasons(model, cfg, {})
            ), other
        o_proj.tp_group = _TP_GROUP
        assert draft._model_disable_reasons(model, cfg, {}) == []

        key = ("sglang.srt.models.dflash", "DFlashMLP", "forward")
        with patch.dict(draft.REVIEWED_SOURCES, {key: "0" * 16}):
            assert draft._model_disable_reasons(model, cfg, {}) == []

        # Subclass overriding forward at class scope or instance override is rejected
        model.forward = lambda *a, **kw: None
        assert any(
            "instance-overridden forward" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        del model.forward

        from sglang.srt.models.dspark import DSparkDraftModel

        class SubDraft(DSparkDraftModel):
            def forward(self, *a, **kw):
                return None

        sub_model = object.__new__(SubDraft)
        torch.nn.Module.__init__(sub_model)
        sub_model.layers = model.layers
        sub_model.norm = model.norm
        assert any(
            "not stock DSparkDraftModel.forward" in r
            for r in draft._model_disable_reasons(sub_model, cfg, {})
        )

        # Missing/bad inner attention and save_kv_cache=False signature checks
        saved_inner = model.layers[0].self_attn.attn
        model.layers[0].self_attn.attn = torch.nn.Identity()
        assert any(
            "signature incompatible" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )

        class _FourArgOnly(torch.nn.Module):
            def forward(self, q, k, v, fb):
                return q

        class _SaveKwOnly(torch.nn.Module):
            def forward(self, q, k, v, fb, *, save_kv_cache):
                return q

        model.layers[0].self_attn.attn = _FourArgOnly()
        model.layers[0].self_attn.save_kv_cache = False
        assert any(
            "save_kv_cache=False" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.layers[0].self_attn.attn = _SaveKwOnly()
        assert draft._model_disable_reasons(model, cfg, {}) == []
        model.layers[0].self_attn.save_kv_cache = True
        model.layers[0].self_attn.attn = saved_inner

        # Tensor branch flag, empty cos_sin_cache, NaN / huge int eps, lazy neg, quant subclass
        model.layers[0].self_attn.save_kv_cache = torch.tensor(True, device=dev)
        assert any(
            "save_kv_cache must be a Python bool" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.layers[0].self_attn.save_kv_cache = True

        saved_cs = model.layers[0].self_attn.rotary_emb.cos_sin_cache
        model.layers[0].self_attn.rotary_emb.cos_sin_cache = torch.empty(
            (0, 64), dtype=torch.float32, device=dev
        )
        assert any(
            "non-empty contiguous fp32" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.layers[0].self_attn.rotary_emb.cos_sin_cache = saved_cs

        model.layers[1].post_attention_layernorm.variance_epsilon = 10**5000
        assert any(
            "variance_epsilon" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.layers[1].post_attention_layernorm.variance_epsilon = dpm.EPS

        saved_w = model.layers[0].self_attn.o_proj.weight
        neg_w = torch.ops.aten._neg_view.default(saved_w)
        assert neg_w.is_neg()
        model.layers[0].self_attn.o_proj.weight = neg_w
        assert any(
            "lazy negated" in r for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.layers[0].self_attn.o_proj.weight = saved_w

        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        class SubUnquant(UnquantizedLinearMethod):
            pass

        model.layers[0].mlp.down_proj.quant_method = SubUnquant()
        assert any(
            "UnquantizedLinearMethod" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.layers[0].mlp.down_proj.quant_method = UnquantizedLinearMethod()

        # Instance-level apply override on quant_method before attach must be rejected
        model.layers[0].mlp.down_proj.quant_method.apply = lambda *a, **kw: None
        assert any(
            "stock UnquantizedLinearMethod" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        del model.layers[0].mlp.down_proj.quant_method.apply

        # Class-level replacements of DSparkDraftModel.forward and UnquantizedLinearMethod.apply
        # before attach must also be rejected
        orig_draft_fwd = DSparkDraftModel.forward
        DSparkDraftModel.forward = lambda self, *a, **kw: None
        try:
            assert any(
                "not stock DSparkDraftModel.forward" in r
                for r in draft._model_disable_reasons(model, cfg, {})
            )
        finally:
            DSparkDraftModel.forward = orig_draft_fwd

        orig_unquant_apply = UnquantizedLinearMethod.apply
        UnquantizedLinearMethod.apply = lambda self, *a, **kw: None
        try:
            assert any(
                "stock UnquantizedLinearMethod" in r
                for r in draft._model_disable_reasons(model, cfg, {})
            )
        finally:
            UnquantizedLinearMethod.apply = orig_unquant_apply

        # Class-level replacement on bypassed DFlashMLP.forward must be rejected
        from sglang.srt.models.dflash import DFlashMLP

        orig_mlp_fwd = DFlashMLP.forward
        DFlashMLP.forward = lambda self, x: x
        try:
            assert any(
                "mlp custom forward hook" in r
                for r in draft._model_disable_reasons(model, cfg, {})
            )
        finally:
            DFlashMLP.forward = orig_mlp_fwd

        # Pre-import functools.wraps decorator on UnquantizedLinearMethod.apply must be rejected
        import functools

        @functools.wraps(orig_unquant_apply)
        def _pre_import_wrapped_apply(self, *a, **kw):
            return orig_unquant_apply(self, *a, **kw)

        UnquantizedLinearMethod.apply = _pre_import_wrapped_apply
        try:
            from pathlib import Path as _Path

            with patch.dict(
                draft._STOCK_CLASS_METHODS,
                {
                    (UnquantizedLinearMethod, "apply"): (
                        _pre_import_wrapped_apply,
                        _pre_import_wrapped_apply.__code__,
                        _Path(
                            __import__(
                                UnquantizedLinearMethod.__module__, fromlist=["*"]
                            ).__file__
                        ).resolve(),
                        UnquantizedLinearMethod.__module__,
                        "UnquantizedLinearMethod.apply",
                        False,
                    )
                },
            ):
                assert any(
                    "stock UnquantizedLinearMethod" in r
                    for r in draft._model_disable_reasons(model, cfg, {})
                )
        finally:
            UnquantizedLinearMethod.apply = orig_unquant_apply

        # In-place __code__ swap on DFlashMLP.forward must be rejected
        from sglang.srt.models.dflash import DFlashAttention

        saved_code = DFlashMLP.forward.__code__
        DFlashMLP.forward.__code__ = DFlashAttention.apply_attention_output.__code__
        try:
            assert any(
                "mlp custom forward hook" in r
                for r in draft._model_disable_reasons(model, cfg, {})
            )
        finally:
            DFlashMLP.forward.__code__ = saved_code

        # Spoofed functools.wraps(stock)(torch.no_grad()(custom)) must fail _is_torch_no_grad_wrapper
        stock_body = DSparkDraftModel.forward.__wrapped__
        spoof = functools.wraps(stock_body)(
            torch.no_grad()(lambda self, *a, **kw: None)
        )
        assert draft._is_torch_no_grad_wrapper(spoof) is False

        # Overriding apply_attention_output or RMSNorm._forward_method must be rejected
        model.layers[0].self_attn.apply_attention_output = lambda out, h: out * 2
        assert any(
            "apply_attention_output" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        del model.layers[0].self_attn.apply_attention_output

        model.norm._forward_method = lambda x: x
        assert any(
            "custom fused-op backend" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        # Missing or None _forward_method on RMSNorm must also be rejected
        model.norm._forward_method = None
        assert any(
            "custom fused-op backend" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        del model.norm._forward_method
        assert any(
            "custom fused-op backend" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        from sglang.srt.layers.layernorm import RMSNorm

        model.norm._forward_method = RMSNorm.forward_aiter.__get__(model.norm, RMSNorm)
        model.norm._resolved_oot_forward = lambda value: value
        assert not draft._has_stock_fused_op_backend(model.norm)
        del model.norm._resolved_oot_forward
        assert not draft._has_stock_fused_op_backend(model.norm)
        model.norm._resolved_oot_forward = None

        # Replacing RMSNorm.forward_hip at class scope must be rejected
        orig_hip = RMSNorm.forward_hip
        RMSNorm.forward_hip = lambda self, x, r=None: x
        try:
            assert any(
                "custom fused-op backend" in r
                for r in draft._model_disable_reasons(model, cfg, {})
            )
        finally:
            RMSNorm.forward_hip = orig_hip

        # Instance-level forward_hip shadow on SiluAndMul must be rejected
        model.layers[0].mlp.act_fn.forward_hip = lambda x: x
        assert any(
            "custom fused-op backend" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        del model.layers[0].mlp.act_fn.forward_hip

        # Callable proxy exposing __self__/__func__ from stock method must be rejected
        stock_bound = model.norm._forward_method

        class _MethodProxy:
            __self__ = stock_bound.__self__
            __func__ = staticmethod(stock_bound.__func__)

            def __call__(self, *a, **kw):
                return stock_bound(*a, **kw)

        proxy = _MethodProxy()
        assert proxy.__self__ is stock_bound.__self__
        assert proxy.__func__ is stock_bound.__func__
        model.norm._forward_method = proxy
        assert any(
            "custom fused-op backend" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.norm._forward_method = stock_bound
        # Pre-attach hook or instance forward override on bypassed o_proj must be rejected
        hook_o = model.layers[0].self_attn.o_proj.register_forward_hook(
            lambda _m, _i, o: o * 2
        )
        try:
            assert any(
                "o_proj: custom forward hook" in r
                for r in draft._model_disable_reasons(model, cfg, {})
            )
        finally:
            hook_o.remove()

        # Missing bias attribute must be rejected (distinct from explicit bias=None)
        del model.layers[0].self_attn.o_proj.bias
        assert any(
            "bias attribute is missing" in r
            for r in draft._model_disable_reasons(model, cfg, {})
        )
        model.layers[0].self_attn.o_proj.bias = None
        # Exercise _attn_pre_o_proj directly on a conforming layer
        attn0 = model.layers[0].self_attn
        attn0.use_table_qk_norm_rope = False

        class _FakeQKV(torch.nn.Module):
            def forward(self, h):
                return (
                    torch.zeros((h.shape[0], 1024), dtype=torch.bfloat16, device=dev),
                    None,
                )

        attn0.qkv_proj = _FakeQKV()
        with patch(
            "sglang.srt.models.dflash.apply_qk_norm",
            side_effect=lambda q, k, *a, **kw: (q, k),
        ):
            pre_out = draft._attn_pre_o_proj(
                attn0,
                torch.arange(7, device=dev),
                torch.zeros((7, dpm.H), dtype=torch.bfloat16, device=dev),
                None,
            )
        assert pre_out.shape == (7, dpm.KO)

    with patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(tp_size=4),
    ):
        assert any(
            "requires TP 8" in r
            for r in draft._model_disable_reasons(_make_fake_model(dev), cfg, {})
        )


def test_fault_injection_does_not_reuse_the_serving_kernel():
    clean, _ = dpm.build_draft_post_mlp(7)
    stalled, _ = dpm.build_draft_post_mlp(7, fault_site=1, fault_after=2)
    later, _ = dpm.build_draft_post_mlp(7, fault_site=1, fault_after=3)
    assert clean is not stalled and stalled is not later
    assert dpm.build_draft_post_mlp(7)[0] is clean


def test_draft_runner_launch_layer_ownership_and_alignment():
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    runner = object.__new__(draft.DraftRunner)
    runner.rank = 0
    runner.npes = 8
    runner.device = dev
    runner.widths = frozenset({7})
    runner.max_w = 7
    dummy_w = torch.empty((1,), dtype=torch.bfloat16, device=dev)
    runner.views = [
        {
            "w_o": dummy_w,
            "w_post": dummy_w,
            "w_gu": dummy_w,
            "w_down": dummy_w,
            "w_next": dummy_w,
        }
        for _ in range(draft.NUM_LAYERS)
    ]
    runner.res_buf = (
        torch.empty((7, dpm.SL), dtype=torch.bfloat16, device=dev),
        torch.empty((7, dpm.SL), dtype=torch.bfloat16, device=dev),
    )
    runner.h_buf = (
        torch.empty((7, dpm.H), dtype=torch.bfloat16, device=dev),
        torch.empty((7, dpm.H), dtype=torch.bfloat16, device=dev),
    )
    runner.cnts = {7: torch.zeros(1, dtype=torch.int32, device=dev)}
    runner.scratch = torch.zeros(1, dtype=torch.uint8, device=dev)
    runner.peers = SimpleNamespace(
        addresses=torch.zeros(8, dtype=torch.int64, device=dev)
    )
    runner.epoch = torch.zeros(8, dtype=torch.int32, device=dev)

    seen_ptrs = []

    def fake_kernel(
        attn_ptr,
        _wo,
        res_in_ptr,
        _rs,
        _wp,
        _wgu,
        _wd,
        _wn,
        _ro,
        h_out_ptr,
        *_rest,
        stream=None,
    ):
        assert attn_ptr % 16 == 0
        assert res_in_ptr % 16 == 0
        assert h_out_ptr % 16 == 0
        seen_ptrs.append(h_out_ptr)

    runner._kernels = {7: fake_kernel}

    raw_attn = torch.zeros((7 * dpm.KO + 1,), dtype=torch.bfloat16, device=dev)
    misaligned_attn = raw_attn[1:].view(7, dpm.KO)
    assert misaligned_attn.is_contiguous() and misaligned_attn.data_ptr() % 16 != 0
    raw_res = torch.zeros((7 * dpm.H + 1,), dtype=torch.bfloat16, device=dev)
    misaligned_res = raw_res[1:].view(7, dpm.H)
    assert misaligned_res.is_contiguous() and misaligned_res.data_ptr() % 16 != 0

    pos_tensor = torch.ones((7, dpm.KO), dtype=torch.bfloat16, device=dev)
    neg_view = torch.ops.aten._neg_view.default(pos_tensor)
    assert neg_view.is_neg()
    resolved = draft._ensure_aligned_contiguous(neg_view)
    assert not resolved.is_neg()
    assert torch.all(resolved == -1.0)

    h0 = runner.launch_layer(0, 7, misaligned_attn, misaligned_res, None)
    assert h0.shape == (7, dpm.H)
    out_a = runner.launch_layer(
        draft.NUM_LAYERS - 1, 7, misaligned_attn, misaligned_res, None
    )
    out_a.fill_(3.0)
    out_b = runner.launch_layer(
        draft.NUM_LAYERS - 1, 7, misaligned_attn, misaligned_res, None
    )
    out_b.fill_(9.0)
    assert out_a.data_ptr() != out_b.data_ptr()
    assert seen_ptrs[-2] == out_a.data_ptr() and seen_ptrs[-1] == out_b.data_ptr()
    assert torch.all(out_a == 3.0)
    assert torch.all(out_b == 9.0)


@pytest.mark.parametrize("drift_rank", [0, 7])
def test_source_drift_keeps_stock_draft_on_all_ranks(monkeypatch, caplog, drift_rank):
    """A changed draft forward on any TP rank must not stop serving or start a fused launch."""
    key = ("sglang.srt.models.dflash", "DFlashMLP", "forward")
    parallel = SimpleNamespace(
        tp_size=draft.TP, tp_rank=0, tp_group=SimpleNamespace(cpu_group=object())
    )
    model = SimpleNamespace(forward=lambda *args, **kwargs: (args, kwargs))
    if drift_rank == 0:
        monkeypatch.setitem(draft.REVIEWED_SOURCES, key, "0" * 16)

    def gather(votes, local, group):
        votes[:] = [local] * draft.TP
        if drift_rank != 0:
            votes[drift_rank] = ((7,), ["DFlashMLP.forward: source unavailable"])

    monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: parallel)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    built = draft.SPEC.build(model, None, SimpleNamespace(widths=(7,)))
    result = built.forward(object(), 42, input_embeds=None)
    assert result == ((42,), {"input_embeds": None})
    assert f"rank {drift_rank}" in caplog.text
    assert "DFlashMLP.forward" in caplog.text
    assert "SGLANG_AMD_MONO_K31_DRAFT=0" in caplog.text
    assert "2bff9ed863" in caplog.text


def test_build_votes_and_draft_forward_routing():
    calls = []
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    class FakeRunner:
        widths = frozenset({7, 14})
        device = dev

        def begin_step(self):
            calls.append(("begin_step",))

        def launch_layer(self, layer_i, rows, attn_out, res0, stream):
            assert res0.dtype == torch.bfloat16
            calls.append(("launch_layer", layer_i, rows, tuple(attn_out.shape)))
            return torch.full(
                (rows, dpm.H), float(layer_i + 1), dtype=torch.bfloat16, device=dev
            )

    def narrow_orig(input_ids, positions, forward_batch, input_embeds=None):
        calls.append(("original", input_embeds))
        return "orig_out"

    model = _make_fake_model(dev)
    model.forward = narrow_orig
    for layer in model.layers:
        layer.input_layernorm = _ConformingNorm(dpm.EPS)
    fake_parallel = SimpleNamespace(
        tp_size=8, tp_rank=0, tp_group=SimpleNamespace(cpu_group=object())
    )

    # SPEC advertises draft-specific numerics bounds (not target MoE/KDA bounds)
    assert set(draft.SPEC.numerics.bounds) == {
        "draft_post_mlp.hidden.cosine",
        "draft_post_mlp.hidden.rel",
    }

    # _build with empty widths enters the TP8 collective vote and fails loudly
    vote_called = []

    def gather_unanimous(out, obj, group=None):
        vote_called.append(obj)
        out[:] = [obj] * 8

    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch("torch.distributed.all_gather_object", side_effect=gather_unanimous),
        patch.object(draft, "DraftRunner", return_value=FakeRunner()),
    ):
        with pytest.raises(RuntimeError, match="empty widths"):
            draft._build(model, None, SimpleNamespace(widths=(), deadline_s=5.0))
        assert len(vote_called) == 1
        wrapped = draft._build(
            model, None, SimpleNamespace(widths=(7, 14), deadline_s=5.0)
        )
    calls.clear()

    # Disagreements on widths raise RuntimeError
    for mixed in (
        [(7,)] * 7 + [(7, 14)],
        [(7,)] * 7 + [()],
    ):
        with patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda out, obj, group=None, m=mixed: out.__setitem__(
                slice(None), [(widths, []) for widths in m]
            ),
        ):
            with pytest.raises(RuntimeError, match="disagree on build plan"):
                draft._agree_build_plan(fake_parallel, (7,))

    with pytest.raises(RuntimeError, match="cpu_group"):
        draft._agree_build_plan(
            SimpleNamespace(tp_size=8, tp_group=SimpleNamespace(cpu_group=None)), (7,)
        )

    with patch(
        "torch.distributed.all_gather_object",
        side_effect=lambda out, obj, group=None: out.__setitem__(
            slice(None), [(True, "")] * 7 + [(False, "oom")]
        ),
    ):
        with pytest.raises(RuntimeError, match="rank 7: oom"):
            draft._collective_check(True, "", 8, object(), "buffer-init")

    x_ok = torch.zeros((7, dpm.H), dtype=torch.bfloat16, device=dev)
    pos7 = torch.arange(7, dtype=torch.int64, device=dev)

    # Plan width mismatch, get_embedding!=False, unknown kwargs delegate untouched
    assert (
        wrapped.forward(
            SimpleNamespace(key=SimpleNamespace(rows=21)),
            None,
            pos7,
            None,
            input_embeds=x_ok,
        )
        == "orig_out"
    )
    # No plan key (a call from outside SGLang's dispatch) also delegates
    for no_key in (None, SimpleNamespace(key=None)):
        assert (
            wrapped.forward(no_key, None, pos7, None, input_embeds=x_ok) == "orig_out"
        )
    # A supported plan whose embedding rows differ is a caller bug, not a fallback
    with (
        patch("torch.cuda.device"),
        pytest.raises(RuntimeError, match="does not match the routed plan"),
    ):
        wrapped.forward(
            SimpleNamespace(key=SimpleNamespace(rows=14)),
            None,
            pos7,
            None,
            input_embeds=x_ok,
        )
    with pytest.raises(TypeError):
        wrapped.forward(
            None,
            None,
            pos7,
            None,
            input_embeds=x_ok,
            get_embedding=torch.tensor([False, False], device=dev),
        )
    with pytest.raises(TypeError):
        wrapped.forward(None, None, pos7, None, bogus_kw=1)
    assert len(calls) == 3 and all(c[0] == "original" for c in calls)
    calls.clear()

    # Keyword-mixed valid call fuses cleanly under torch.no_grad()
    from sglang.kernels.plugin_kernels.amd.spec import ShapeKey

    good_plan = SimpleNamespace(key=ShapeKey("target_verify", 1, 7))
    grad_enabled = []

    def _fake_attn_prefix(attn, pos, h, fb):
        grad_enabled.append(torch.is_grad_enabled())
        return torch.zeros((h.shape[0], dpm.KO), dtype=torch.bfloat16, device=dev)

    with (
        patch.object(draft, "_attn_pre_o_proj", side_effect=_fake_attn_prefix),
        patch("torch.cuda.device"),
        patch("torch.cuda.current_stream", return_value=None),
        patch(
            "torch.cuda.is_current_stream_capturing", return_value=False
        ) as capturing,
        patch.object(draft.logger, "info") as report,
    ):
        with torch.enable_grad():
            out = wrapped.forward(
                good_plan, None, pos7, forward_batch=None, input_embeds=x_ok
            )
        assert grad_enabled == [False] * draft.NUM_LAYERS
        assert calls[0] == ("begin_step",)
        assert len(calls) == 1 + draft.NUM_LAYERS
        report.assert_not_called()
        capturing.return_value = True
        wrapped.forward(None, None, pos7, None, input_embeds=x_ok)
        report.assert_not_called()
        model._embed_cast_dtype = torch.bfloat16
        for _ in range(2):
            wrapped.forward(good_plan, None, pos7, None, input_embeds=x_ok.float())
        report.assert_called_once()
        assert report.call_args.args[1:] == (draft.SPEC.name, "target_verify", 1, 7)
    assert out.next_token_logits is None
    assert torch.all(out.hidden_states == 5.0)


def test_flydsl_cache_keeps_a_writable_shared_dir(tmp_path, monkeypatch):
    """A writable configured cache is used as is, like the kimi_k31 wide launch,
    even when it is not private (aiter's shared jit cache is 0755)."""
    shared = tmp_path / "flydsl_cache"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(shared))
    draft._ensure_writable_flydsl_cache()
    assert os.environ["FLYDSL_RUNTIME_CACHE_DIR"] == str(shared)


@pytest.mark.parametrize("configured", ["", "read_only"])
def test_flydsl_cache_falls_back_to_home(tmp_path, monkeypatch, configured):
    home = tmp_path / "home"
    monkeypatch.setattr(draft.Path, "home", lambda: home)
    if configured:
        monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / configured))
        monkeypatch.setattr(draft.os, "access", lambda path, mode: False)
    else:
        monkeypatch.delenv("FLYDSL_RUNTIME_CACHE_DIR", raising=False)
    draft._ensure_writable_flydsl_cache()
    assert os.environ["FLYDSL_RUNTIME_CACHE_DIR"] == str(home / ".flydsl" / "cache")
    assert (home / ".flydsl" / "cache").is_dir()


def test_check_unquant_linear_reads_tp_group_world_size():
    """Regression: SGLang #42588 replaced linear.tp_size with linear.tp_group."""
    from sglang.srt.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    parallel_tp8 = SimpleNamespace(tp_group=None, tp_rank=0, tp_size=8)
    with patch("sglang.srt.layers.linear.get_parallel", return_value=parallel_tp8):
        qkv = QKVParallelLinear(
            7168, 64, 96, 16, bias=False, params_dtype=torch.bfloat16
        )
        o_proj = RowParallelLinear(
            96 * 64, 7168, bias=False, params_dtype=torch.bfloat16
        )
        gate_up = MergedColumnParallelLinear(
            7168, [14336, 14336], bias=False, params_dtype=torch.bfloat16
        )
        down = RowParallelLinear(14336, 7168, bias=False, params_dtype=torch.bfloat16)

    assert (
        draft._check_unquant_linear(
            qkv,
            QKVParallelLinear,
            UnquantizedLinearMethod,
            (1024, dpm.H),
            "qkv",
            False,
            None,
        )
        == []
    )
    assert (
        draft._check_unquant_linear(
            o_proj,
            RowParallelLinear,
            UnquantizedLinearMethod,
            (dpm.H, dpm.KO),
            "o",
            True,
            None,
        )
        == []
    )
    assert (
        draft._check_unquant_linear(
            gate_up,
            MergedColumnParallelLinear,
            UnquantizedLinearMethod,
            (dpm.GU, dpm.H),
            "gu",
            False,
            None,
        )
        == []
    )
    assert (
        draft._check_unquant_linear(
            down,
            RowParallelLinear,
            UnquantizedLinearMethod,
            (dpm.H, dpm.I),
            "down",
            True,
            None,
        )
        == []
    )

    o_proj.tp_group = SimpleNamespace(world_size=4)
    assert any(
        "tp_size" in reason
        for reason in draft._check_unquant_linear(
            o_proj,
            RowParallelLinear,
            UnquantizedLinearMethod,
            (dpm.H, dpm.KO),
            "o",
            True,
            None,
        )
    )
    o_proj.tp_group = None
    assert any(
        "tp_size" in reason
        for reason in draft._check_unquant_linear(
            o_proj,
            RowParallelLinear,
            UnquantizedLinearMethod,
            (dpm.H, dpm.KO),
            "o",
            True,
            None,
        )
    )

    o_proj.tp_size = draft.TP
    assert any(
        "tp_size" in reason
        for reason in draft._check_unquant_linear(
            o_proj,
            RowParallelLinear,
            UnquantizedLinearMethod,
            (dpm.H, dpm.KO),
            "o",
            True,
            None,
        )
    )
