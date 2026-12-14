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
