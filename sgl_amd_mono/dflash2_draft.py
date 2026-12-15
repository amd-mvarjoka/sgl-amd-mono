# SPDX-License-Identifier: Apache-2.0
"""The monokernel spec of SGLang's ``DFlash2DraftModel``, which the Muse Spark
(``muse_spark/draft.py``) and Kimi-K3.1 (``kimi_k31/dflash_draft.py``) DFLASH drafts
share. SGLang finds one spec an architecture and model type and both drafts are
``qwen3``, so this one selects each checkpoint's own spec by its hidden size: its
checks, build and widths. A draft of another hidden size keeps SGLang's forward, as
does one whose other ``hf_config`` requirements its member spec does not meet.

SGLang routes the union of the members' widths; a member runs the steps of its own
widths and SGLang's forward runs the rest.
"""

from __future__ import annotations

import logging

import msgspec

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_amd_mono.kimi_k31 import dflash_draft as kimi_k31
from sgl_amd_mono.muse_spark import draft as muse_spark

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "isa",
        "widths",
        "key",
        "rows",
    ),
    "srt/models/dflash.py": ("config", "block_size", "forward"),
}

MEMBERS = (muse_spark, kimi_k31)


class OneOf:
    """An ``hf_config`` requirement met by any of ``values``: SGLang compares a config
    value with ``!=`` (``install_monokernel_forward``), which reflects to this class."""

    def __init__(self, *values):
        self.values = tuple(values)

    def __eq__(self, other):
        return other in self.values

    def __ne__(self, other):
        return other not in self.values

    def __hash__(self):
        return hash(self.values)

    def __repr__(self):
        return f"one of {list(self.values)}"


def member(hf_config):
    """The member spec module whose hidden size ``hf_config`` has, or None."""
    hidden = getattr(hf_config, "hidden_size", None)
    for mod in MEMBERS:
        if mod.SPEC.requires.hf_config["hidden_size"] == hidden:
            return mod
    return None


def _mismatch(spec: MonoSpec, hf_config) -> list[str]:
    """``spec``'s ``hf_config`` requirements ``hf_config`` misses, as SGLang checks them."""
    return [
        f"config.{key} {getattr(hf_config, key, None)!r} is not {want!r}"
        for key, want in spec.requires.hf_config.items()
        if getattr(hf_config, key, None) != want
    ]


def _devices() -> dict:
    out: dict = {}
    for mod in MEMBERS:
        for isa, lim in mod.SPEC.devices.items():
            prev = out.get(isa)
            if prev is not None:
                assert (prev.tp_sizes, prev.resident_blocks) == (
                    lim.tp_sizes,
                    lim.resident_blocks,
                ), f"{isa}: the DFlash2 draft members' launch grids differ"
                lim = DeviceLimits(
                    widths=tuple(sorted({*prev.widths, *lim.widths})),
                    tp_sizes=lim.tp_sizes,
                    resident_blocks=lim.resident_blocks,
                )
            out[isa] = lim
    return out


class _Routed:
    """A member's built monokernels on its own widths, SGLang's forward on the rest."""

    def __init__(self, built, widths: frozenset, original):
        self.built, self.widths, self.original = built, widths, original

    def forward(self, plan, *args, **kwargs):
        if int(plan.key.rows) in self.widths:
            return self.built.forward(plan, *args, **kwargs)
        return self.original(*args, **kwargs)


def _tokens_per_request(model) -> int:
    mod = member(model.config)
    if mod is None or mod.SPEC.tokens_per_request is None:
        return int(model.block_size)
    return mod.SPEC.tokens_per_request(model)


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    mod = member(hf_config)
    if mod is None or mod.SPEC.config_disable_reasons is None:
        return []
    return mod.SPEC.config_disable_reasons(cfg, hf_config)


def _model_disable_reasons(model, hf_config, copies) -> list[str]:
    mod = member(hf_config)
    if mod is None or _mismatch(mod.SPEC, hf_config):
        return []  # _build keeps SGLang's forward
    return mod.SPEC.model_disable_reasons(model, hf_config, copies)


def _build(model, hf_config, ctx):
    original = model.forward
    mod = member(hf_config)
    spec = None if mod is None else mod.SPEC
    why = (
        ["no member has its hidden size"]
        if spec is None
        else _mismatch(spec, hf_config)
    )
    own = ()
    if not why:
        limits = spec.devices.get(ctx.isa)
        own = tuple(w for w in ctx.widths if limits and w in limits.widths)
        if not own:
            why = [
                f"{spec.name} has none of the widths {list(ctx.widths)} on {ctx.isa}"
            ]
    if why:
        logger.info("monokernel %s: %s: the normal forward", SPEC.name, "; ".join(why))
        return _Routed(None, frozenset(), original)
    # SGLang logs the routed steps under the family's name
    logger.info("monokernel %s: %s serves this draft", SPEC.name, spec.name)
    built = spec.build(model, hf_config, msgspec.structs.replace(ctx, widths=own))
    return _Routed(built, frozenset(own), original)


SPEC = MonoSpec(
    name="dflash2_draft_family",
    devices=_devices(),
    features=frozenset().union(*(mod.SPEC.features for mod in MEMBERS)),
    requires=Requirements(
        attention_backends=frozenset.intersection(
            *(mod.SPEC.requires.attention_backends for mod in MEMBERS)
        ),
        hf_config={
            "model_type": "qwen3",
            "hidden_size": OneOf(
                *(mod.SPEC.requires.hf_config["hidden_size"] for mod in MEMBERS)
            ),
        },
    ),
    numerics=Numerics(
        NumericsKind.TOLERANCE,
        {k: v for mod in MEMBERS for k, v in mod.SPEC.numerics.bounds.items()},
    ),
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # the members' MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
    tokens_per_request=_tokens_per_request,
    # Kimi-K3.1's draft attention reads SGLang's paged KV indices, and a member's steps
    # outside its widths run SGLang's forward: no served step leaves metadata unread
    unread_metadata=frozenset(),
)
