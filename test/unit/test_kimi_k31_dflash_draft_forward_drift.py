# SPDX-License-Identifier: Apache-2.0
"""The DFLASH draft sources that ``kimi_k31/dflash_draft.py`` reproduces for a
routed step, pinned in ``dflash_draft.REVIEWED_SOURCES``.

``dflash_draft._Draft.forward`` reproduces ``DFlashDraftModel.forward`` and
``DFlashDecoderLayer.forward`` around ``dflash_draft_post``, which fuses the MLP
convolution's ``prepare``, both convolutions' ``finish`` / ``finish_add_norm`` (the
``_grouped_conv`` arithmetic) and ``DFlashMLP.forward``. At attach time a mismatch
keeps the stock draft forward on all ranks.
"""

import sys

import pytest

from sgl_amd_mono.kimi_k31 import dflash_draft as draft

# Every SGLang source the routed draft step bypasses; written out here so that
# deleting a pin from REVIEWED_SOURCES fails instead of dropping its test.
BYPASSED = {
    ("sglang.srt.models.dflash", "DFlashDraftModel.forward"),
    ("sglang.srt.models.dflash", "DFlashDecoderLayer.forward"),
    ("sglang.srt.models.dflash", "DFlashMLP.forward"),
    ("sglang.srt.models.dflash", "DFlashGroupedConv.prepare"),
    ("sglang.srt.models.dflash", "DFlashGroupedConv.finish"),
    ("sglang.srt.models.dflash", "DFlashGroupedConv.finish_add_norm"),
    ("sglang.srt.models.dflash", "DFlashGroupedConv._convolve"),
    ("sglang.srt.models.dflash", "_grouped_conv"),
}


def test_every_bypassed_source_is_pinned():
    assert set(draft.REVIEWED_SOURCES) == BYPASSED


@pytest.mark.parametrize(
    ("mod_name", "qualname"), sorted(draft.REVIEWED_SOURCES), ids=lambda p: p
)
def test_the_served_draft_source_has_not_drifted(mod_name, qualname):
    __import__(mod_name)
    want = draft.REVIEWED_SOURCES[mod_name, qualname]
    got = draft.dspark.source_digest(draft._reviewed_source(mod_name, qualname))
    assert got == want, (
        f"{qualname} changed ({want} -> {got}). Read the upstream diff, update "
        f"sgl_amd_mono/kimi_k31/dflash_draft.py's reproduction if a routed draft step "
        f"is affected, then put {got} in REVIEWED_SOURCES."
    )


def test_drifted_source_disables_the_fused_draft(monkeypatch):
    key = ("sglang.srt.models.dflash", "DFlashGroupedConv.prepare")
    __import__(key[0])
    assert draft._source_drift_reasons() == []
    monkeypatch.setitem(draft.REVIEWED_SOURCES, key, "0" * 16)
    (reason,) = draft._source_drift_reasons()
    assert (
        "DFlashGroupedConv.prepare" in reason and "reviewed 0000000000000000" in reason
    )
    assert sys.modules[key[0]] is not None
