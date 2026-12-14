"""Kimi-K3.1 serving tests on MI35x, TP8, one request per step.

ARGS is the DFLASH recipe for CI's speed and accuracy comparisons. DSPARK_ARGS
also exercises the draft monokernel: seven draft rows and eight verify rows.
"""

import os

MODEL = os.environ.get("KIMI_K31_MODEL_PATH", "moonshotai/Kimi-K3.1-Pro")
DRAFT = os.environ.get(
    "KIMI_K31_DFLASH_MODEL_PATH", "RadixArk/Kimi-K3.1-Dflash2-Preview"
)
DSPARK_DRAFT = os.environ.get(
    "KIMI_K31_DSPARK_MODEL_PATH", "Inferact/Kimi-K3.1-Pro-DSpark"
)
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_AITER_K3_OPT": "1",
    "AITER_FLYDSL_FORCE": "1",
    # the MXFP4 experts in aiter's gate / up interleaved layout
    "AITER_SITUV2_A8W4": "1",
}
# Without --enable-amd-monokernel, so a test can launch the normal path too.
_TARGET_ARGS = [
    "--trust-remote-code",
    "--tp",
    "8",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--max-running-requests",
    "1",
]
_DRAFT_ARGS = [
    "--speculative-draft-attention-backend",
    "triton",
    # K1 reads and writes the ReplaySSM ring
    "--enable-linear-replayssm-spec",
]
ARGS = [
    *_TARGET_ARGS,
    "--speculative-algorithm",
    "DFLASH",
    "--speculative-draft-model-path",
    DRAFT,
    "--speculative-num-draft-tokens",
    "6",
    *_DRAFT_ARGS,
]
DSPARK_ARGS = [
    *_TARGET_ARGS,
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DSPARK_DRAFT,
    "--speculative-draft-model-revision",
    "e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f",
    "--speculative-dspark-block-size",
    "7",
    "--speculative-draft-kv-cache-dtype",
    "fp8_e4m3",
    *_DRAFT_ARGS,
]
