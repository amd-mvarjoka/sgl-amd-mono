# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 wide launches: the option word a server runs."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.kimi_k31 import opt, wide


def test_default_option_word_is_every_bit(monkeypatch) -> None:
    """A server runs every option bit unless ``SGLANG_AMD_MONO_K31_WIDE_OPT`` gives another word (0: none)."""
    bits = [
        v
        for k, v in vars(opt).items()
        if k.startswith("OPT_") and k != "OPT_SMALL_ROWS"
    ]
    assert all(v > 0 and v & (v - 1) == 0 for v in bits) and len(set(bits)) == len(bits)
    assert sum(bits) == opt.WIDE_OPT
    monkeypatch.delenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT", raising=False)
    assert wide._layer_opt() == opt.WIDE_OPT
    monkeypatch.setenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT", value="0")
    assert wide._layer_opt() == 0


def test_default_option_word_tiles_meet_the_tile_constraints() -> None:
    """The default word's tile configs differ from option word 0's only in stages the tile-config bits name, and
    cover the bucket at every row count."""
    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    for b in range(wide.NARROW + 1, top + 1):
        for c0, c1 in zip(wide._row_cfgs(b), wide._row_cfgs(b, opt.WIDE_OPT)):
            bm0, bn0, _, _, ks0 = (int(v) for v in c0.split(":"))
            bm1, bn1, wm, wn, ks1 = (int(v) for v in c1.split(":"))
            assert ks1 == ks0 and wm * wn == 8, (b, c0, c1)
            assert -(-b // bm1) == -(-b // bm0), (b, c0, c1)
            assert bm1 % (16 * wm) == 0 and bn1 % (16 * wn) == 0, (b, c1)


def _step_wide():
    """KDA layers 1, 2 (the second writes a bank block), DSA post layer 3 (a run's entry), KDA layer 4."""

    def kda(i, nvb, write, t1):
        return SimpleNamespace(i=i, nvb=nvb, write=write, t1=t1)

    w = object.__new__(wide.Wide)
    w.bb = SimpleNamespace(start_layer=0, end_layer=5)
    w.layers = {
        1: kda(1, 1, False, False),
        2: kda(2, 1, True, True),
        4: kda(4, 2, False, True),
    }
    w.dsa_layers = {3: SimpleNamespace(i=3, nvb=2)}
    w.entry = {3}
    return w


@pytest.mark.parametrize("gram_cache", [False, True])
def test_step_builds_follow_the_layer_order(monkeypatch, gram_cache: bool) -> None:
    """``_step_builds`` gives the gram_cached each launch of a step takes (what warmup() compiles), counted
    separately for the KDA layer launches and the DSA post launches, and the capture variant of the KDA layer
    after a captured layer."""
    monkeypatch.setattr(wide, "_gram_cache", lambda: gram_cache)
    w = _step_wide()
    kda, dsa = w._step_builds(set(), "attn_res")
    assert sorted(kda) == [1, 2, 4] and sorted(dsa) == [3]
    grams = {i: g for i, (_, g) in kda.items()}
    if gram_cache:
        assert grams == {1: (0, 1), 2: (1, 2), 4: (2, 2)} and dsa == {3: 0}
    else:
        assert grams == {1: None, 2: None, 4: None} and dsa == {3: None}
    assert all(v["capture"] is False for v, _ in kda.values())

    kda, _ = w._step_builds({3}, "prefix")
    assert {i: v["capture"] for i, (v, _) in kda.items()} == {
        1: False,
        2: False,
        4: "prefix",
    }


def _kda_warmup_wide(monkeypatch, b):
    """KDA layers 1-4 of one variant and weight format: 2 is a copy of 1, 3 differs from it only in eps, 4 only in
    onorm_eps."""
    from aiter.ops.flydsl.kernels import tensor_shim

    from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pa

    def kda(i, eps=1e-6, onorm_eps=1e-5):
        return SimpleNamespace(
            i=i,
            nvb=1,
            write=False,
            t1=True,
            eps=eps,
            onorm_eps=onorm_eps,
            ip_fmt=None,
            ip_split=None,
            o_fmt=None,
            front_rows=None,
            up_norm=None,
            kda_w={},
        )

    w = object.__new__(wide.Wide)
    w.L = 8
    w.state_bf16, w.ring = False, True
    w.device = torch.device("cpu")
    w.group = None
    w.bb = SimpleNamespace(start_layer=0, end_layer=5, dspark_layers_to_capture=None)
    w.layers = {1: kda(1), 2: kda(2), 3: kda(3, eps=1e-5), 4: kda(4, onorm_eps=1e-6)}
    w.dsa_layers, w.entry = {}, set()
    w.slots = {i: i for i in w.layers}
    w.buckets = (b,)
    w.epoch = torch.zeros(4, dtype=torch.int32)
    built = []
    w._build_launch = lambda *, pk, b, L, v, cfg, gram_cached=None: (
        built.append((pk.i, v, gram_cached)) or (lambda *args: None)
    )
    w._launch_args = lambda *args: ()
    w._ensure = lambda *, b, L: dict(cfg=None, core=None)
    monkeypatch.setattr(pa, "kda_table", lambda *args, **kwargs: None)
    monkeypatch.setattr(tensor_shim, "_run_compiled", lambda exe, *args: exe(*args))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return w, built


@pytest.mark.parametrize("gram_cache", [False, True])
def test_kda_warmup_builds_what_a_step_builds(monkeypatch, gram_cache: bool) -> None:
    """warmup() launches each distinct KDA layer build once, with the variant and gram_cached a step passes
    (``_step_builds``), and keys the builds by both norm epsilons."""
    monkeypatch.setattr(wide, "_gram_cache", lambda: gram_cache)
    b = 32
    w, built = _kda_warmup_wide(monkeypatch, b)

    w.warmup(buckets=(b,))

    kda_b, _ = w._step_builds(set(), "attn_res")
    # with the Gram cache, the copy (layer 2) differs from layer 1 in gram_cached
    warmed = [1, 2, 3, 4] if gram_cache else [1, 3, 4]
    assert built == [(i, *kda_b[i]) for i in warmed]
    assert int(w.epoch[0].item()) == len(warmed)
