# Kimi-K3.1

On MI350X and MI355X (gfx950, TP8), `--enable-amd-monokernel` enables target
verification for DSpark and DFLASH. [spec.py](spec.py) selects the target
launches. See [the serving recipes](../../test/e2e/kimi_k31_server.py) for
`DSPARK_ARGS` and `ARGS` (DFLASH).

## DSpark draft

The fused draft is enabled by default and requires **SGLang commit `2bff9ed863`
or later** with matching DFlash and DSpark sources. Set
`SGLANG_AMD_MONO_K31_DRAFT=0` before startup to keep SGLang's draft forward
without disabling target verification.

For the matching five-layer draft with Triton attention, [draft.py](draft.py)
keeps SGLang's attention through the attention core. Each layer then runs one
[fused launch](gfx950/draft_post_mlp.py) for the output projection, TP reductions,
MLP and normalization. Steps outside the routed widths use SGLang's forward.

At startup, all TP ranks check the functions pinned in `REVIEWED_SOURCES`.
If any rank finds changed or unreadable source, all ranks use SGLang's draft
forward. The warning names the affected function. Other model and TP validation
errors still stop startup.

## DFLASH draft

Work in progress: the kernel and serving tests have not run yet.

The Kimi-K3.1 DFLASH draft is a `DFlash2DraftModel` like Muse Spark's; the
[family spec](../dflash2_draft.py) selects [dflash_draft.py](dflash_draft.py) by
its hidden size. `SGLANG_AMD_MONO_K31_DRAFT=0` also keeps SGLang's forward for
this draft.

Each layer keeps SGLang's attention half: the attention convolution's `prepare`
and the MLA attention with its `o_proj` all-reduce. One
[fused launch](gfx950/dflash_draft_post.py) then runs the attention
convolution's output side with the residual add and post-attention norm, the MLP
convolution (projection and input side), the MLP with its TP reduction, and the
MLP convolution's output side inside the next norm. The block size is
`--speculative-num-draft-tokens`, and the launches cover up to 128 rows. The
same `REVIEWED_SOURCES` check applies.
