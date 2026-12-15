# SPDX-License-Identifier: Apache-2.0
"""One Kimi-K3.1 DFLASH draft layer's output convolutions + MLP + next-norm launch on gfx950.

Fuses what follows the attention of a ``DFlashDecoderLayer`` (TP = 8) into one
persistent launch::

    attention conv (side 1) + residual add -> post_attention_layernorm + AG
    -> mlp conv projection (H -> 2 * TAPS * G) -> mlp conv (side 0)
    -> gate_up_proj -> SiLU * up -> down_proj -> TP8 RS
    -> mlp conv (side 1) + residual add -> next norm + AG -> h_out

The attention output arrives full width: SGLang's MLA attention all-reduces its
``o_proj``. The residual stream stays column-sharded ``[m, SL]`` between launches, as
in ``draft_post_mlp``; layer 0 reads its slice of the full-width embeddings
(``res_stride = H``, base offset ``2 * rank * SL``). A row's position in its draft
block is ``row % block_size``; a tap ``j`` reads the row ``j`` before it only inside
the block.

The convolution follows ``dflash_grouped_conv``: products and sums in FP32, rounded
to BF16 once before the residual add, with the projection's deltas rounded to BF16
like a GEMM output. The side-1 deltas of the attention convolution come from SGLang's
``prepare`` (BF16, unit group stride, row stride ``dlt_ld``); the MLP convolution's
are this launch's FP32 split-K partials, summed in order.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_rsq,
    load_ptr64,
    rsrc,
    wave_sum,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import sreg
from sgl_amd_mono.kimi_k31.gfx950 import draft_post_mlp as dpm
from sgl_amd_mono.kimi_k31.gfx950.stages import coll
from sgl_amd_mono.kimi_k31.gfx950.stages.gemm_coll import (
    _arrive_all,
    _push_band_flag,
    dev_emit,
)
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import BK, DEPTH, RW, mma_tile
from sgl_amd_mono.kimi_k31.plan import Plan

SOURCES = kernel_sources(__name__)

TP = coll.TP
H = dpm.H
SL = dpm.SL
I = dpm.I
GU = dpm.GU
EPS = dpm.EPS
TAPS = 2  # dflash_config.conv_kernel_size
GS = 16  # dflash_config.conv_group_size: channels a group
G = H // GS  # 448
NKP = 2 * TAPS * G  # kernel_projection outputs, laid out [side, tap, group]
CNT_STRIDE = dpm.CNT_STRIDE
SILU_TILES_N = dpm.SILU_TILES_N
MAX_M = dpm.MAX_M
MAX_KS_GU = dpm.MAX_KS_GU
MAX_KS_D = dpm.MAX_KS_D
MIN_RB_D = dpm.MIN_RB_O  # the smallest down band, bm 16 / ks 4
MIN_RB_S = dpm.MIN_RB_S
CT = SL // 128
TN_GU = GU // 128
TN_KP = NKP // 128  # 14

_BUILDS: dict = {}


def _validate(m: int, block_size: int, layout_m: int) -> int:
    """The row capacity ``cap`` of the layout; raises on an unsupported build."""
    if not isinstance(m, int) or isinstance(m, bool) or not (1 <= m <= MAX_M):
        raise ValueError(f"unsupported draft row count m={m!r} (expected 1..{MAX_M})")
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size < 1
        or m % block_size
    ):
        raise ValueError(
            f"block_size={block_size!r} must be a positive divisor of m={m}"
        )
    if (
        not isinstance(layout_m, int)
        or isinstance(layout_m, bool)
        or not (0 <= layout_m <= MAX_M)
    ):
        raise ValueError(f"unsupported layout_m={layout_m!r} (expected 0..{MAX_M})")
    return m if layout_m == 0 else max(m, layout_m)


def gemm_configs(m: int):
    """(gate_up / projection, down, SiLU band rows): ``draft_post_mlp``'s, whose MLP
    shape this layer shares; the projection has gate_up's K and tiling."""
    _, ggu, gd, rb_s = dpm.gemm_configs(m)
    return ggu, gd, rb_s


def plan(m: int, block_size: int, layout_m: int = 0) -> Plan:
    """Build-time region and stage plan at ``m`` rows.

    With ``layout_m > 0`` every region is sized for ``cap = max(m, layout_m)``, so the
    flag regions sit at the same byte offsets for every width sharing one
    ``PeerBuffer`` and scratch buffer.
    """
    cap = _validate(m, block_size, layout_m)
    ggu, gd, rb_s = gemm_configs(m)
    ct_d, rb_d = SL // gd.bn, gd.bm // gd.ks
    nb_d = (m + rb_d - 1) // rb_d
    tm_gu = (m + ggu.bm - 1) // ggu.bm
    tn_gu, tn_kp = GU // ggu.bn, NKP // ggu.bn
    tmd, tnd = (m + gd.bm - 1) // gd.bm, H // gd.bn
    n_sr_bands = (m + rb_s - 1) // rb_s

    assert SL % gd.bn == 0 and NKP % ggu.bn == 0 and (H // ggu.ks) % SL == 0
    assert gd.bm % gd.ks == 0 and ggu.bm % rb_s == 0 and gd.bm % rb_s == 0
    assert BLOCKS % gd.ks == 0 and nb_d * ct_d <= BLOCKS
    assert 64 * TAPS + tn_kp * ggu.ks <= THREADS

    cap_nb = (cap + MIN_RB_D - 1) // MIN_RB_D
    cap_sr_bands = (cap + MIN_RB_S - 1) // MIN_RB_S
    cap_tm_ks = max(MAX_KS_GU, ((cap + 63) // 64) * 4)

    p = Plan()
    # Peer regions (both parity halves)
    p.region("xs1", TP * cap * 8)
    p.region("ag1", cap * H * 2)
    p.region("agf1", TP * cap * 8)
    p.region("rs2", TP * cap * SL * 2)
    p.region("fl2", TP * BLOCKS * 8)
    p.region("xs2", TP * cap * 8)
    p.region("ag2", cap * H * 2)
    p.region("agf2", TP * cap * 8)

    # Local scratch regions
    p.region("res1", cap * SL * 2, peer=False)
    p.region("kp_part", MAX_KS_GU * cap * NKP * 4, peer=False)
    p.region("kp_done", cap_tm_ks * TN_KP * 8, peer=False)
    p.region("xconv", cap * H * 2, peer=False)
    p.region("xc_done", cap * 8, peer=False)
    p.region("gu_part", MAX_KS_GU * cap * GU * 4, peer=False)
    p.region("gu_done", cap_tm_ks * TN_GU * 8, peer=False)
    p.region("act", cap * I * 2, peer=False)
    p.region("act_done", cap_sr_bands * SILU_TILES_N * 8, peer=False)
    p.region("acc_d", MAX_KS_D * cap * H * 4, peer=False)
    p.region("d_red", cap * SL * 2, peer=False)
    p.region("pdone2", cap_nb * CT * 8, peer=False)

    p.stage("norm1", m, waits_on=("norm1",), all_ranks=True)
    p.stage("kproj", tm_gu * tn_kp * ggu.ks, waits_on=("norm1",), all_ranks=True)
    p.stage("conv0", m, waits_on=("norm1", "kproj"), all_ranks=True)
    p.stage("gate_up", tm_gu * tn_gu * ggu.ks, waits_on=("conv0",))
    p.stage("silu_red", n_sr_bands * SILU_TILES_N, waits_on=("gate_up",))
    p.stage("down", tmd * tnd * gd.ks, waits_on=("silu_red", "down"))
    p.stage("rs2_red", nb_d * ct_d, waits_on=("down",), all_ranks=True)
    p.stage("norm2", m, waits_on=("rs2_red", "norm2"), all_ranks=True)
    p.stage("ag2_take", m, waits_on=("norm2",), all_ranks=True)
    return p.check()


def counters(m: int) -> int:
    """Number of int32 arrival counter words (the down tiles) for ``m`` rows."""
    _, gd, _ = gemm_configs(m)
    return ((m + gd.bm - 1) // gd.bm) * (H // gd.bn) * CNT_STRIDE


def _f32x8(vec):
    return [x for e in range(4) for x in bf2_f32(vec[e])]


def _bf8(r, word, cm=0):
    """8 bf16 at i32 word ``word`` of ``r`` as f32."""
    return _f32x8(
        fx.Vector(bo.buffer_load(r, word, vec_width=4, dtype=T.i32, cache_modifier=cm))
    )


def _tap8(r, row, j, pos, ld, col, cm):
    """8 bf16 of row ``row - j`` (columns ``col ..``) as f32, zero outside the block."""
    if j == 0:
        return _bf8(r, (row * ld + col) // 2, cm)
    inside = pos >= j
    vals = _bf8(r, (inside.select(row - j, row) * ld + col) // 2, cm)
    return [inside.select(v, fx.Float32(0.0)) for v in vals]


def _delta(dlt, ld, ks, m, row, col):
    """The convolution delta at ``(row, col)``: a BF16 ``[m, ld]`` tensor (``ks == 0``),
    or the BF16 rounding of ``ks`` FP32 split-K partials ``[ks, m, NKP]``."""
    r = rsrc(dlt)
    if ks == 0:
        return fx.Float32(
            fx.BFloat16(bo.buffer_load(r, row * ld + col, vec_width=1, dtype=T.bf16))
        )
    s = fx.Float32(
        bo.buffer_load(
            r, row * NKP + col, vec_width=1, dtype=T.f32, cache_modifier=CM_DEV
        )
    )
    for sk in range_constexpr(1, ks):
        s = s + fx.Float32(
            bo.buffer_load(
                r,
                (sk * m + row) * NKP + col,
                vec_width=1,
                dtype=T.f32,
                cache_modifier=CM_DEV,
            )
        )
    return bf16_round(s)


@flyc.jit
def _wait_block_rows(c, row, block_size, pdone, rb, ct):
    """Wait for the reduced pieces of ``row`` and of each row before it in its block
    that a tap reads."""
    tid = c["tid"]
    pos = row % block_size
    for j in range_constexpr(TAPS):
        if (tid >= 64 * j) & (tid < 64 * j + ct) & (pos >= j):
            c["poll"]([(pdone, ((row - j) // rb) * ct + tid - 64 * j, 1)])
    gpu.barrier()


@flyc.jit
def _conv_add_norm_ag_row(
    c,
    row,
    m,
    block_size,
    src,
    src_ld,
    src_col0,
    src_cm,
    dlt,
    dlt_ld,
    dlt_ks,
    dlt_col0,
    base1,
    res_in,
    res_stride,
    res_out,
    w_norm,
    eps,
    red,
):
    """This rank's columns of ``conv(src)[row] + res_in[row]`` into ``res_out`` (the
    side-1 convolution, as ``finish_add_norm``), then its RMSNorm + AllGather push."""
    tid = c["tid"]
    lane, wave = tid % 64, tid // 64
    rank = c["rank"]
    pos = row % block_size

    q8 = SL // 8  # 112
    upw = (q8 + WAVES - 1) // WAVES  # 14
    q = fx.min(wave * upw + lane, q8 - 1)
    live = (lane < upw) & ((wave * upw + lane) < q8)
    col = 8 * q
    # 8 channels of one group: GS is a multiple of 8
    grp = (rank * SL + col) // GS

    r_src, r_base = rsrc(src), rsrc(base1)
    acc = None
    for j in range_constexpr(TAPS):
        d = _delta(dlt, dlt_ld, dlt_ks, m, row, dlt_col0 + j * G + grp)
        xs = _tap8(r_src, row, j, pos, src_ld, src_col0 + col, src_cm)
        bs = _bf8(r_base, (j * H + rank * SL + col) // 2)
        terms = [(bs[e] + d) * xs[e] for e in range(8)]
        acc = terms if acc is None else [a + t for a, t in zip(acc, terms)]
    rs = _bf8(rsrc(res_in), (row * res_stride + col) // 2, CM_DEV)
    xs = [bf16_round(bf16_round(acc[e]) + rs[e]) for e in range(8)]
    if live:
        bo.buffer_store(
            fx.Vector.from_elements(
                [
                    bf16_pair(xs[2 * k], xs[2 * k + 1]).bitcast(fx.Int32)
                    for k in range(4)
                ],
                fx.Int32,
            ),
            rsrc(res_out),
            (row * SL + col) // 2,
            cache_modifier=CM_DEV,
        )

    ss = xs[0] * xs[0]
    for e in range_constexpr(1, 8):
        ss = ss + xs[e] * xs[e]
    wtot = wave_sum(live.select(ss, fx.Float32(0.0)))
    if lane == 0:
        fx.ptr_store(wtot, red + wave)
    gpu.barrier()

    if tid == 0:
        mine = fx.ptr_load(red)
        for w in range_constexpr(1, WAVES):
            mine = mine + fx.ptr_load(red + w)
        for p in range_constexpr(TP):
            c["put"](c["xs_of"](p), rank * m + row, mine)
        got = c["poll"](
            [(c["xs_own"], src_rank * m + row, 1) for src_rank in range(TP)]
        )
        total = got[0][0].bitcast(fx.Float32)
        for src_rank in range_constexpr(1, TP):
            total = total + got[src_rank][0].bitcast(fx.Float32)
        fx.ptr_store(total, red + WAVES)
    gpu.barrier()

    total_ss = fx.ptr_load(red + WAVES)
    inv_rms = hw_rsq(total_ss * fx.Float32(1.0 / H) + fx.Float32(eps))
    ws = _bf8(rsrc(w_norm), (rank * SL + col) // 2)
    vec = fx.Vector.from_elements(
        [
            bf16_pair(
                xs[2 * k] * inv_rms * ws[2 * k],
                xs[2 * k + 1] * inv_rms * ws[2 * k + 1],
            ).bitcast(fx.Int32)
            for k in range(4)
        ],
        fx.Int32,
    )
    ags = [c["ag_of"](p) for p in range(TP)]
    if live:
        for p in range_constexpr(TP):
            bo.buffer_store(
                vec,
                rsrc(ags[p].value),
                (row * H + rank * SL + col) // 2,
                cache_modifier=CM_SYS,
            )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    coll.put_each_peer(c, [("agf", rank * m + row, fx.Int32(1))])


@flyc.jit
def _conv0_row(tid, row, block_size, m, x, kp_part, kp_ks, base0, out):
    """Full-width side-0 convolution of the gathered ``x[row]`` into ``out[row]``."""
    pos = row % block_size
    r_x, r_base, r_out = rsrc(x), rsrc(base0), rsrc(out)
    for u in range(tid, H // 8, THREADS):
        col = 8 * u
        grp = col // GS
        acc = None
        for j in range_constexpr(TAPS):
            d = _delta(kp_part, NKP, kp_ks, m, row, j * G + grp)
            xs = _tap8(r_x, row, j, pos, H, col, CM_SYS)
            bs = _bf8(r_base, (j * H + col) // 2)
            terms = [(bs[e] + d) * xs[e] for e in range(8)]
            acc = terms if acc is None else [a + t for a, t in zip(acc, terms)]
        bo.buffer_store(
            fx.Vector.from_elements(
                [
                    bf16_pair(acc[2 * k], acc[2 * k + 1]).bitcast(fx.Int32)
                    for k in range(4)
                ],
                fx.Int32,
            ),
            r_out,
            (row * H + col) // 2,
            cache_modifier=CM_DEV,
        )


@flyc.jit
def _rs_piece(c, piece, m, rb, bn, out, pdone):
    """Sum the TP partials of ``piece`` in rank order into BF16 ``out [m, SL]``."""
    tid = c["tid"]
    q8 = bn // 8
    ct = SL // bn
    if tid < TP:
        c["poll"]([(c["fl_own"], tid * BLOCKS + piece, 1)])
    gpu.barrier()
    band, cj = piece // ct, piece % ct
    r_out, r_rs = rsrc(out), rsrc(c["rs_own"].value)
    for u in range(tid, rb * q8, THREADS):
        row = band * rb + u // q8
        col = cj * bn + 8 * (u % q8)
        if row < m:
            got = [
                fx.Vector(
                    bo.buffer_load(
                        r_rs,
                        (src * m * SL + row * SL + col) // 2,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_SYS,
                    )
                )
                for src in range(TP)
            ]
            acc = None
            for src in range_constexpr(TP):
                cur = _f32x8(got[src])
                acc = cur if acc is None else [a + b for a, b in zip(acc, cur)]
            bo.buffer_store(
                fx.Vector.from_elements(
                    [
                        bf16_pair(acc[2 * k], acc[2 * k + 1]).bitcast(fx.Int32)
                        for k in range(4)
                    ],
                    fx.Int32,
                ),
                r_out,
                (row * SL + col) // 2,
                cache_modifier=CM_DEV,
            )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](pdone, piece, fx.Int32(1))


def build_dflash_draft_post(
    m: int,
    *,
    block_size: int,
    launches: int = 5,
    eps: float = EPS,
    layout_m: int = 0,
    fault_site: int = 0,
    fault_after: int = 0,
):
    """Build the launch for ``m`` rows of ``block_size``-row draft blocks; returns
    ``(launch, plan)``."""
    layout_m = _validate(m, block_size, layout_m)
    key = (m, block_size, launches, float(eps), layout_m, fault_site, fault_after)
    if key in _BUILDS:
        return _BUILDS[key]
    keyed = key_tuple(
        {
            "m": m,
            "block_size": block_size,
            "launches": launches,
            "eps": float(eps),
            "layout_m": layout_m,
            "fault_site": fault_site,
            "fault_after": fault_after,
        },
        SOURCES,
    )
    ggu, gd, rb_s = gemm_configs(m)
    pl = plan(m, block_size, layout_m=layout_m)
    offs, half = pl.peer_offsets
    soffs, _ = pl.scratch_offsets
    fo = 2 * half
    offs1 = {"xs": offs["xs1"], "ag": offs["ag1"], "agf": offs["agf1"]}
    offs2 = {
        "rs": offs["rs2"],
        "fl": offs["fl2"],
        "xs": offs["xs2"],
        "ag": offs["ag2"],
        "agf": offs["agf2"],
    }

    kt_gu, ktd = H // ggu.ks, I // gd.ks
    assert kt_gu % BK == 0 and ktd % BK == 0 and kt_gu % SL == 0
    nown = kt_gu // SL

    tm_gu = (m + ggu.bm - 1) // ggu.bm
    tn_gu, tn_kp = GU // ggu.bn, NKP // ggu.bn
    tmd, tnd = (m + gd.bm - 1) // gd.bm, H // gd.bn
    n_kp = tm_gu * tn_kp * ggu.ks
    n_gu = tm_gu * tn_gu * ggu.ks
    n_d = tmd * tnd * gd.ks
    n_kp_wait = tn_kp * ggu.ks
    rb_d, ct_d = gd.bm // gd.ks, SL // gd.bn
    nb_d = (m + rb_d - 1) // rb_d
    n_sr = ((m + rb_s - 1) // rb_s) * SILU_TILES_N

    gems = (ggu, gd)
    bmx = max(g.bm for g in gems)
    bnx = max(g.bn for g in gems)
    cwords = max(g.bm * (g.bn + 4) for g in gems)

    @fx.struct
    class AbLds:
        xs: fx.Array[fx.Int32, 2 * bmx * RW, 16]
        ws: fx.Array[fx.Int32, 2 * bnx * RW, 16]

    @fx.struct
    class CLds:
        c: fx.Array[fx.Float32, cwords, 16]

    @fx.union
    class Smem:
        ab: AbLds
        c: CLds

    @fx.struct
    class Small:
        slot: fx.Array[fx.Int32, 4, 16]
        red: fx.Array[fx.Float32, WAVES + 1, 16]

    name = f"k31_dflash_draft_post_m{m}_b{block_size}_c{layout_m}_l{launches}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dflash_draft_post_kernel(
        attn_out: Int64,
        dlt_a: Int64,
        dlt_ld: Int32,
        base_a: Int64,
        res_in: Int64,
        res_stride: Int32,
        w_post: Int64,
        w_kp: Int64,
        base_m: Int64,
        w_gu: Int64,
        w_down: Int64,
        w_next: Int64,
        res_out: Int64,
        h_out: Int64,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
    ):
        own = load_ptr64(peers, rank)
        with guard.scope(
            guard.Guard(
                epoch,
                own=own,
                peers=peers,
                rank=rank,
                npes=TP,
                flags_offset=fo,
                fault_site=fault_site or None,
                fault_after=fault_after,
            )
        ):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            alloc = fx.SharedAllocator()
            st = alloc.allocate(Smem)
            small = alloc.allocate(Small).peek()
            slot, red = small.slot.ptr, small.red.ptr
            lds, cl = st.ab.peek(), st.c.peek().c.ptr

            c1 = coll.region_context(
                peers, rank, epoch, slot_i, offs1, half, tid, bid, launches
            )
            c2 = coll.region_context(
                peers, rank, epoch, slot_i, offs2, half, tid, bid, launches
            )

            res1 = scratch + fx.Int64(soffs["res1"])
            kp_part = scratch + fx.Int64(soffs["kp_part"])
            kp_done = sreg(scratch, soffs["kp_done"], "kp_done")
            xconv = scratch + fx.Int64(soffs["xconv"])
            xc_done = sreg(scratch, soffs["xc_done"], "xc_done")
            gu_part = scratch + fx.Int64(soffs["gu_part"])
            gu_done = sreg(scratch, soffs["gu_done"], "gu_done")
            act = scratch + fx.Int64(soffs["act"])
            act_done = sreg(scratch, soffs["act_done"], "act_done")
            acc_d = scratch + fx.Int64(soffs["acc_d"])
            d_red = scratch + fx.Int64(soffs["d_red"])
            pdone2 = sreg(scratch, soffs["pdone2"], "pdone2")
            # base_kernel [2, TAPS, H]: side 1 follows side 0
            base_a1 = base_a + fx.Int64(TAPS * H * 2)
            base_m1 = base_m + fx.Int64(TAPS * H * 2)

            # Stage 1: attention conv + residual -> res1; post_attention_layernorm + AG -> ag1
            for row in range(bid, m, BLOCKS):
                _conv_add_norm_ag_row(
                    c1,
                    row,
                    m,
                    block_size,
                    attn_out,
                    H,
                    rank * SL,
                    0,
                    dlt_a,
                    dlt_ld,
                    0,
                    0,
                    base_a1,
                    res_in,
                    res_stride,
                    res1,
                    w_post,
                    eps,
                    red,
                )

            # Stage 2: mlp conv projection of ag1 -> kp_part (f32 partials) + kp_done
            x_ag1 = c1["ag_own"].value
            for task in range(bid, n_kp, BLOCKS):
                sk = task % ggu.ks
                tile = task // ggu.ks
                m0 = (tile // tn_kp) * ggu.bm
                n0 = (tile % tn_kp) * ggu.bn
                rows = fx.min(m0 + ggu.bm, m) - m0
                j0 = (sk * kt_gu) // SL
                for i in range(tid, rows * nown, THREADS):
                    c1["poll"](
                        [(c1["agf_own"], (j0 + i % nown) * m + m0 + i // nown, 1)]
                    )
                gpu.barrier()
                mma_tile(
                    tid,
                    x_ag1,
                    H,
                    m,
                    m0,
                    w_kp,
                    H,
                    NKP,
                    n0,
                    sk * kt_gu,
                    kt_gu,
                    ggu.bm,
                    ggu.bn,
                    ggu.wm,
                    ggu.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    dev_emit(
                        kp_part + fx.Int64(sk) * (m * NKP * 4), NKP, n0, m, NKP, True
                    ),
                    DEPTH,
                    None,
                    cl,
                    CM_SYS,
                )
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == 0:
                    c1["put"](kp_done, tile * ggu.ks + sk, fx.Int32(1))

            # Stage 3: mlp conv (side 0) of ag1 -> xconv [m, H] + xc_done
            for row in range(bid, m, BLOCKS):
                pos = row % block_size
                for j in range_constexpr(TAPS):
                    if (tid >= 64 * j) & (tid < 64 * j + TP) & (pos >= j):
                        c1["poll"]([(c1["agf_own"], (tid - 64 * j) * m + row - j, 1)])
                if (tid >= 64 * TAPS) & (tid < 64 * TAPS + n_kp_wait):
                    w = tid - 64 * TAPS
                    c1["poll"](
                        [
                            (
                                kp_done,
                                ((row // ggu.bm) * tn_kp + w // ggu.ks) * ggu.ks
                                + w % ggu.ks,
                                1,
                            )
                        ]
                    )
                gpu.barrier()
                _conv0_row(
                    tid, row, block_size, m, x_ag1, kp_part, ggu.ks, base_m, xconv
                )
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == 0:
                    c1["put"](xc_done, row, fx.Int32(1))

            # Stage 4: gate_up_proj of xconv -> gu_part + gu_done
            for task in range(bid, n_gu, BLOCKS):
                sk = task % ggu.ks
                tile = task // ggu.ks
                m0 = (tile // tn_gu) * ggu.bm
                n0 = (tile % tn_gu) * ggu.bn
                rows = fx.min(m0 + ggu.bm, m) - m0
                if tid < rows:
                    c1["poll"]([(xc_done, m0 + tid, 1)])
                gpu.barrier()
                mma_tile(
                    tid,
                    xconv,
                    H,
                    m,
                    m0,
                    w_gu,
                    H,
                    GU,
                    n0,
                    sk * kt_gu,
                    kt_gu,
                    ggu.bm,
                    ggu.bn,
                    ggu.wm,
                    ggu.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    dev_emit(
                        gu_part + fx.Int64(sk) * (m * GU * 4), GU, n0, m, GU, True
                    ),
                    DEPTH,
                    None,
                    cl,
                    CM_DEV,
                )
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == 0:
                    c1["put"](gu_done, tile * ggu.ks + sk, fx.Int32(1))

            # Stage 5: silu_red -> act [m, I] + act_done
            for task in range(bid, n_sr, BLOCKS):
                dpm._silu_mul_band(
                    c1,
                    task,
                    m,
                    rb_s,
                    ggu.bm,
                    ggu.ks,
                    gu_part,
                    gu_done,
                    act,
                    act_done,
                )

            # Stage 6: down_proj -> merge -> push rs2 + fl2
            for task in range(bid, n_d, BLOCKS):
                sk = task % gd.ks
                tile = task // gd.ks
                m0 = (tile // tnd) * gd.bm
                n0 = (tile % tnd) * gd.bn
                band_lo = m0 // rb_s
                band_hi = (fx.min(m0 + gd.bm, m) - 1) // rb_s
                nbands = band_hi - band_lo + 1
                ni_lo = (sk * ktd) // dpm.SILU_TILE_N
                ni_hi = ((sk + 1) * ktd - 1) // dpm.SILU_TILE_N
                nni = ni_hi - ni_lo + 1
                if tid < nbands * nni:
                    b_idx = band_lo + tid // nni
                    ni_idx = ni_lo + tid % nni
                    c1["poll"]([(act_done, b_idx * SILU_TILES_N + ni_idx, 1)])
                gpu.barrier()
                mma_tile(
                    tid,
                    act,
                    I,
                    m,
                    m0,
                    w_down,
                    I,
                    H,
                    n0,
                    sk * ktd,
                    ktd,
                    gd.bm,
                    gd.bn,
                    gd.wm,
                    gd.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    dev_emit(acc_d + fx.Int64(sk) * (m * H * 4), H, n0, m, H, True),
                    DEPTH,
                    None,
                    cl,
                    CM_DEV,
                )
                _arrive_all(tid, cnt, tile, gd.ks, slot, stride=CNT_STRIDE)
                piece = ((m0 + sk * rb_d) // rb_d) * ct_d + (n0 % SL) // gd.bn
                _push_band_flag(
                    c2,
                    acc_d,
                    m,
                    H,
                    m0 + sk * rb_d,
                    rb_d,
                    n0,
                    gd.bn,
                    gd.ks,
                    "part",
                    SL,
                    piece,
                )

            # Stage 7: rs2_red -> d_red [m, SL] + pdone2
            for piece in range(bid, nb_d * ct_d, BLOCKS):
                _rs_piece(c2, piece, m, rb_d, gd.bn, d_red, pdone2)

            # Stage 8: mlp conv (side 1) + res1 -> res_out; next norm + AG -> ag2
            for row in range(bid, m, BLOCKS):
                _wait_block_rows(c2, row, block_size, pdone2, rb_d, ct_d)
                _conv_add_norm_ag_row(
                    c2,
                    row,
                    m,
                    block_size,
                    d_red,
                    SL,
                    0,
                    CM_DEV,
                    kp_part,
                    NKP,
                    ggu.ks,
                    TAPS * G,
                    base_m1,
                    res1,
                    fx.Int32(SL),
                    res_out,
                    w_next,
                    eps,
                    red,
                )

            # Stage 9: wait for every rank's ag2 row and copy it to h_out [m, H]
            r_ag2 = rsrc(c2["ag_own"].value)
            r_ho = rsrc(h_out)
            for row in range(bid, m, BLOCKS):
                if tid < TP:
                    c2["poll"]([(c2["agf_own"], tid * m + row, 1)])
                gpu.barrier()
                for u in range(tid, H // 8, THREADS):
                    v = fx.Vector(
                        bo.buffer_load(
                            r_ag2,
                            (row * H + 8 * u) // 2,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_SYS,
                        )
                    )
                    bo.buffer_store(v, r_ho, (row * H + 8 * u) // 2)

    @flyc.jit
    def launch(
        attn_out: Int64,
        dlt_a: Int64,
        dlt_ld: Int32,
        base_a: Int64,
        res_in: Int64,
        res_stride: Int32,
        w_post: Int64,
        w_kp: Int64,
        base_m: Int64,
        w_gu: Int64,
        w_down: Int64,
        w_next: Int64,
        res_out: Int64,
        h_out: Int64,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):  # noqa: B008
        _ = keyed
        dflash_draft_post_kernel(
            attn_out,
            dlt_a,
            dlt_ld,
            base_a,
            res_in,
            res_stride,
            w_post,
            w_kp,
            base_m,
            w_gu,
            w_down,
            w_next,
            res_out,
            h_out,
            cnt,
            scratch,
            peers,
            rank,
            epoch,
            slot_i,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILDS[key] = (launch, pl)
    return launch, pl
