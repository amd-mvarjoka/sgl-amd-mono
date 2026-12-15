# SPDX-License-Identifier: Apache-2.0
"""The Kimi-K3.1 DFLASH draft monokernel on CPU: the launch plan, the draft
configurations it refuses before load, the block size it routes, and the DFlash2
draft family's selection between the Muse Spark and Kimi-K3.1 drafts."""

import os
from types import SimpleNamespace
from unittest import mock

import msgspec
import pytest

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono import dflash2_draft
from sgl_amd_mono.kimi_k31 import dflash_draft as draft
from sgl_amd_mono.kimi_k31.gfx950 import dflash_draft_post as ddp
from sgl_amd_mono.muse_spark import draft as muse_draft

PEER_REGIONS = {"xs1", "ag1", "agf1", "rs2", "fl2", "xs2", "ag2", "agf2"}
LOCAL_REGIONS = {
    "res1",
    "kp_part",
    "kp_done",
    "xconv",
    "xc_done",
    "gu_part",
    "gu_done",
    "act",
    "act_done",
    "acc_d",
    "d_red",
    "pdone2",
}


def _hf_config(**overrides):
    """The Kimi-K3.1 DFLASH draft's config.json fields the spec reads."""
    fields = dict(
        architectures=["DFlash2DraftModel"],
        rms_norm_eps=1e-5,
        hidden_act="silu",
        dflash_config={
            "attention_mode": "mla",
            "aux_hidden_stream": "attn_res",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 32,
            "target_layer_ids": [7, 23, 51, 67, 83, 91],
        },
        **draft.DRAFT_CONFIG,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _blocks(width):
    return [b for b in range(ddp.TAPS, 17) if width % b == 0]


@pytest.mark.parametrize("width", draft.DRAFT_WIDTHS)
def test_every_width_plans(width):
    for block in _blocks(width):
        pl = ddp.plan(width, block)
        offs, half = pl.peer_offsets
        soffs, scratch = pl.scratch_offsets
        assert set(offs) == PEER_REGIONS and set(soffs) == LOCAL_REGIONS
        assert half > 0 and scratch > 0 and ddp.counters(width) > 0


@pytest.mark.parametrize("block", [5, 6, 8])
def test_every_width_of_a_block_shares_one_layout(block):
    widths = [w for w in draft.DRAFT_WIDTHS if w % block == 0]
    cap = max(widths)
    ref = ddp.plan(cap, block, layout_m=cap)
    for width in widths:
        pl = ddp.plan(width, block, layout_m=cap)
        assert pl.peer_offsets == ref.peer_offsets
        assert pl.scratch_offsets == ref.scratch_offsets
        for is_peer in (True, False):
            offs, total = pl.peer_offsets if is_peer else pl.scratch_offsets
            spans = sorted(
                (offs[r.name], offs[r.name] + r.nbytes)
                for r in pl.regions
                if r.peer == is_peer
            )
            assert all(a_end <= b for (_, a_end), (b, _) in zip(spans, spans[1:]))
            assert spans[-1][1] <= total


@pytest.mark.parametrize(
    ("m", "block", "layout_m"),
    [(0, 1, 0), (ddp.MAX_M + 6, 6, 0), (True, 1, 0), (7, 6, 0), (6, 0, 0), (6, 6, -1)],
)
def test_plan_refuses_an_unsupported_build(m, block, layout_m):
    with pytest.raises(ValueError):
        ddp.plan(m, block, layout_m=layout_m)


def test_widths_cover_whole_blocks_up_to_the_row_limit():
    assert max(draft.DRAFT_WIDTHS) <= ddp.MAX_M
    for block in range(ddp.TAPS, 17):
        want = {block * b for b in range(1, 17) if block * b <= ddp.MAX_M}
        assert want <= set(draft.DRAFT_WIDTHS), block


def test_the_draft_config_is_accepted():
    assert draft._config_disable_reasons(None, _hf_config()) == []


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ({"kv_lora_rank": 256}, "kv_lora_rank"),
        ({"hidden_size": 8192}, "hidden_size"),
        ({"rms_norm_eps": 1e-6}, "rms_norm_eps"),
        ({"hidden_act": "gelu"}, "hidden_act"),
    ],
)
def test_a_different_draft_config_is_refused(override, named):
    (reason,) = draft._config_disable_reasons(None, _hf_config(**override))
    assert named in reason


@pytest.mark.parametrize(
    ("key", "value"),
    [("conv_group_size", 32), ("conv_kernel_size", 3), ("attention_mode", "gqa")],
)
def test_a_different_convolution_or_attention_is_refused(key, value):
    hf = _hf_config()
    hf.dflash_config[key] = value
    (reason,) = draft._config_disable_reasons(None, hf)
    assert f"dflash_config.{key}" in reason


def test_a_hyper_connection_draft_is_refused():
    hf = _hf_config()
    hf.dflash_config["use_hc"] = True
    (reason,) = draft._config_disable_reasons(None, hf)
    assert "use_hc" in reason


@pytest.mark.parametrize(("num_draft", "want"), [(6, 6), (None, 5)])
def test_the_block_is_the_workers_not_the_checkpoints(num_draft, want):
    spec_cfg = SimpleNamespace(speculative_num_draft_tokens=num_draft)
    with mock.patch("sglang.srt.runtime_context.get_spec", return_value=spec_cfg):
        assert draft._block_size(SimpleNamespace(block_size=5)) == want


def test_the_family_selects_the_draft_by_hidden_size():
    assert dflash2_draft.member(_hf_config()) is draft
    hf = SimpleNamespace(**muse_draft.SPEC.requires.hf_config)
    assert dflash2_draft.member(hf) is muse_draft
    assert dflash2_draft.member(_hf_config(hidden_size=4096)) is None


def test_the_hidden_size_requirement_compares_as_sglang_does():
    want = dflash2_draft.SPEC.requires.hf_config["hidden_size"]
    for mod in dflash2_draft.MEMBERS:
        assert not (mod.SPEC.requires.hf_config["hidden_size"] != want)
    assert 4096 != want and None != want  # noqa: E711
    assert dflash2_draft._mismatch(dflash2_draft.SPEC, _hf_config()) == []
    (reason,) = dflash2_draft._mismatch(
        dflash2_draft.SPEC, _hf_config(hidden_size=4096)
    )
    assert "hidden_size 4096 is not one of" in reason


def test_the_family_routes_the_union_of_the_widths():
    for isa, limits in dflash2_draft.SPEC.devices.items():
        want = set()
        for mod in dflash2_draft.MEMBERS:
            if isa in mod.SPEC.devices:
                want |= set(mod.SPEC.widths(isa))
        assert limits.widths == tuple(sorted(want))
    assert dflash2_draft.SPEC.unread_metadata == frozenset()


def _fake_member(widths, built):
    spec = SimpleNamespace(
        name="fake_draft",
        requires=SimpleNamespace(
            hf_config={
                "model_type": "qwen3",
                "hidden_size": draft.DRAFT_CONFIG["hidden_size"],
                "kv_lora_rank": 512,
            }
        ),
        devices={"gfx950": SimpleNamespace(widths=widths)},
        build=built,
        model_disable_reasons=lambda *a: ["checked"],
    )
    return SimpleNamespace(SPEC=spec)


def _ctx(widths):
    return registry.BuildContext(
        isa="gfx950", widths=tuple(widths), deadline_s=1.0, copies={}
    )


def test_a_member_builds_and_runs_only_its_widths():
    seen = {}

    def build(model, hf_config, ctx):
        seen["widths"] = ctx.widths
        return SimpleNamespace(forward=lambda plan, *a, **k: ("member", plan.key.rows))

    model = SimpleNamespace(forward=lambda *a, **k: "sglang")
    with mock.patch.object(dflash2_draft, "MEMBERS", (_fake_member((6, 12), build),)):
        hf = _hf_config()
        assert dflash2_draft._model_disable_reasons(model, hf, {}) == ["checked"]
        routed = dflash2_draft._build(model, hf, _ctx((6, 8, 12, 16)))
    assert seen["widths"] == (6, 12)

    def plan(rows):
        return SimpleNamespace(key=SimpleNamespace(rows=rows))

    assert routed.forward(plan(12)) == ("member", 12)
    assert routed.forward(plan(8)) == "sglang"


def test_a_draft_its_member_does_not_take_keeps_sglangs_forward():
    def build(*a):
        raise AssertionError("built a draft the member does not take")

    model = SimpleNamespace(forward=lambda *a, **k: "sglang")
    with mock.patch.object(dflash2_draft, "MEMBERS", (_fake_member((6,), build),)):
        hf = _hf_config(kv_lora_rank=256)
        assert dflash2_draft._model_disable_reasons(model, hf, {}) == []
        routed = dflash2_draft._build(model, hf, _ctx((6,)))
    assert routed.forward(SimpleNamespace(key=SimpleNamespace(rows=6))) == "sglang"


@pytest.mark.parametrize(
    ("env", "want"),
    [
        ({}, "sgl_amd_mono.dflash2_draft:SPEC"),
        (
            {"SGLANG_AMD_MONO_MUSE_DRAFT": "0"},
            "sgl_amd_mono.kimi_k31.dflash_draft:SPEC",
        ),
        ({"SGLANG_AMD_MONO_K31_DRAFT": "0"}, "sgl_amd_mono.muse_spark.draft:SPEC"),
        ({"SGLANG_AMD_MONO_MUSE_DRAFT": "0", "SGLANG_AMD_MONO_K31_DRAFT": "0"}, None),
    ],
)
def test_the_switches_register_the_drafts_left(env, want):
    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SGLANG_AMD_MONO_MUSE_DRAFT", "SGLANG_AMD_MONO_K31_DRAFT")
    }
    with (
        mock.patch.dict(os.environ, {**clean, **env}, clear=True),
        mock.patch.dict(registry._REGISTRY, clear=True),
    ):
        sgl_amd_mono.register_specs()
        specs = registry._REGISTRY[sgl_amd_mono.BACKEND]
        assert specs.get(("DFlash2DraftModel", None)) == want
        dspark = specs.get(("DSparkDraftModel", None))
        assert (dspark is None) == ("SGLANG_AMD_MONO_K31_DRAFT" in env)


def test_build_context_replace_keeps_the_other_fields():
    ctx = _ctx((6, 12))
    narrowed = msgspec.structs.replace(ctx, widths=(6,))
    assert (narrowed.isa, narrowed.deadline_s, narrowed.widths) == ("gfx950", 1.0, (6,))
