# SPDX-License-Identifier: Apache-2.0
"""The DSpark/DFlash draft sources that ``kimi_k31/draft.py`` reproduces for a
routed step, pinned in ``draft.REVIEWED_SOURCES``.

``draft._attn_pre_o_proj`` reproduces ``DFlashAttention.forward`` up to
``o_proj``, ``draft._Draft.forward`` reproduces ``DFlashDraftModel.forward`` and
``DFlashDecoderLayer.forward`` around ``draft_post_mlp``, and ``draft_post_mlp``
fuses ``apply_attention_output``, ``o_proj`` and ``DFlashMLP.forward``. At attach
time a mismatch refuses monokernel installation and stops startup.
"""

import sys

import pytest

from sgl_amd_mono.kimi_k31 import draft

# Every SGLang source the routed draft step bypasses; written out here so that
# deleting a pin from draft.REVIEWED_SOURCES fails instead of dropping its test.
BYPASSED = {
    ("sglang.srt.models.dflash", "DFlashAttention", "forward"),
    ("sglang.srt.models.dflash", "DFlashAttention", "apply_attention_output"),
    ("sglang.srt.models.dflash", "DFlashMLP", "forward"),
    ("sglang.srt.models.dflash", "DFlashDecoderLayer", "forward"),
    ("sglang.srt.models.dflash", "DFlashDraftModel", "forward"),
    ("sglang.srt.models.dspark", "DSparkDraftModel", "forward"),
}


def test_every_bypassed_source_is_pinned():
    assert set(draft.REVIEWED_SOURCES) == BYPASSED


@pytest.mark.parametrize(
    ("mod_name", "cls_name", "attr"),
    sorted(draft.REVIEWED_SOURCES),
    ids=lambda p: p,
)
def test_the_served_draft_source_has_not_drifted(mod_name, cls_name, attr):
    __import__(mod_name)
    want = draft.REVIEWED_SOURCES[mod_name, cls_name, attr]
    got = draft.source_digest(getattr(getattr(sys.modules[mod_name], cls_name), attr))
    assert got == want, (
        f"{cls_name}.{attr} changed ({want} -> {got}). Read the upstream diff, update "
        f"sgl_amd_mono/kimi_k31/draft.py's reproduction if a routed draft step is "
        f"affected, then put {got} in draft.REVIEWED_SOURCES."
    )


def test_drifted_source_disables_the_fused_draft(monkeypatch):
    key = ("sglang.srt.models.dflash", "DFlashMLP", "forward")
    __import__(key[0])
    assert draft._source_drift_reasons() == []
    monkeypatch.setitem(draft.REVIEWED_SOURCES, key, "0" * 16)
    (reason,) = draft._source_drift_reasons()
    assert "DFlashMLP.forward" in reason and "reviewed 0000000000000000" in reason
