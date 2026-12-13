# SPDX-License-Identifier: Apache-2.0
"""One Kimi-K3.1 DSpark draft layer's post-attention + MLP + next-norm launch on gfx950.

Fuses 8 unfused SGLang launches per layer into 1 persistent, deterministic launch (TP = 8)::

    o_proj (KO=768 -> H=7168) -> TP8 RS + residual add -> post_attention_layernorm + AG
    -> gate_up_proj (H=7168 -> 2*I=3584) -> SiLU * up (I=1792)
    -> down_proj (I=1792 -> H=7168) -> TP8 RS + residual add -> next_norm + AG -> h_out

The residual stream stays column-sharded ``[m, SL]`` (``SL = 896``) across layers 1..4.
Layer 0 reads its rank slice directly from the full-width ``[m, H]`` embedding tensor
(``res_stride = H``, base offset ``2 * rank * SL``); layers 1..4 pass ``res_stride = SL``.
Layer 4 passes ``model.norm.weight`` as ``w_next`` so the final norm is fused too.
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
    hw_exp2,
    hw_rsq,
    load_ptr64,
    rsrc,
    wave_sum,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import sreg
from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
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
H = 7168
SL = H // TP  # 896
KO = 768  # 12 local attention heads x head_dim 64
I = 1792  # 14336 / 8
GU = 2 * I  # 3584
EPS = 1e-5
LOG2E = 1.4426950408889634
CNT_STRIDE = 32
SILU_TILE_N = 128
SILU_TILES_N = I // SILU_TILE_N  # 14
MAX_M = 128
MAX_KS_O = 4
MAX_KS_GU = 8
MAX_KS_D = 4
MIN_RB_O = 4
MIN_RB_S = 8
CT = SL // 128  # 7
TN_GU = GU // 128  # 28

_BUILDS: dict = {}


def _validate_m(m: int) -> int:
    if not isinstance(m, int) or isinstance(m, bool) or not (1 <= m <= MAX_M):
        raise ValueError(f"unsupported draft row count m={m!r} (expected 1..{MAX_M})")
    return m


def _validate_layout_m(m: int, layout_m: int) -> int:
    _validate_m(m)
    if (
        not isinstance(layout_m, int)
        or isinstance(layout_m, bool)
        or not (0 <= layout_m <= MAX_M)
    ):
        raise ValueError(f"unsupported layout_m={layout_m!r} (expected 0..{MAX_M})")
    return m if layout_m == 0 else max(m, layout_m)


def gemm_configs(m: int) -> tuple[Gemm, Gemm, Gemm, int]:
    """Select (go, ggu, gd, rb_s) for ``1 <= m <= MAX_M`` so every GEMM fits in 1 wave."""
    _validate_m(m)
    if m <= 16:
        return (
            Gemm(bm=16, bn=128, wm=1, wn=8, ks=4),
            Gemm(bm=16, bn=128, wm=1, wn=8, ks=8),
            Gemm(bm=16, bn=128, wm=1, wn=8, ks=4),
            8,
        )
    if m <= 32:
        return (
            Gemm(bm=32, bn=128, wm=2, wn=4, ks=4),
            Gemm(bm=32, bn=128, wm=2, wn=4, ks=8),
            Gemm(bm=32, bn=128, wm=2, wn=4, ks=4),
            8,
        )
    if m <= 64:
        return (
            Gemm(bm=64, bn=128, wm=4, wn=2, ks=4),
            Gemm(bm=64, bn=128, wm=4, wn=2, ks=8),
            Gemm(bm=64, bn=128, wm=4, wn=2, ks=4),
            8,
        )
    return (
        Gemm(bm=64, bn=128, wm=4, wn=2, ks=2),
        Gemm(bm=64, bn=128, wm=4, wn=2, ks=4),
        Gemm(bm=64, bn=128, wm=4, wn=2, ks=2),
        16,
    )


def plan(m: int, layout_m: int = 0) -> Plan:
    """Build-time region and stage plan for ``draft_post_mlp`` at row count ``m``.

    When ``layout_m > 0``, every peer and local scratch region is sized for
    ``cap = max(m, layout_m)`` (using max split-K and tile counts across ``1..cap``)
    so every synchronization flag region sits at the exact same disjoint byte offset
    across all widths sharing one ``PeerBuffer`` and scratch buffer.
    """
    cap = _validate_layout_m(m, layout_m)
    go, ggu, gd, rb_s = gemm_configs(m)
    ct_o, ct_d = SL // go.bn, SL // gd.bn
    rb_o, rb_d = go.bm // go.ks, gd.bm // gd.ks
    nb_o = (m + rb_o - 1) // rb_o
    nb_d = (m + rb_d - 1) // rb_d
    tmo, tno = (m + go.bm - 1) // go.bm, H // go.bn
    tm_gu, tn_gu = (m + ggu.bm - 1) // ggu.bm, GU // ggu.bn
    tmd, tnd = (m + gd.bm - 1) // gd.bm, H // gd.bn
    n_sr_bands = (m + rb_s - 1) // rb_s

    assert SL % go.bn == 0 and SL % gd.bn == 0
    assert go.bm % go.ks == 0 and gd.bm % gd.ks == 0
    assert ggu.bm % rb_s == 0 and gd.bm % rb_s == 0
    assert BLOCKS % go.ks == 0 and BLOCKS % gd.ks == 0
    assert nb_o * ct_o <= BLOCKS and nb_d * ct_d <= BLOCKS

    cap_nb = (cap + MIN_RB_O - 1) // MIN_RB_O
    cap_sr_bands = (cap + MIN_RB_S - 1) // MIN_RB_S
    cap_gu_tm_ks = max(MAX_KS_GU, ((cap + 63) // 64) * 4)

    p = Plan()
    # Peer regions (double-buffered across parity halves; fixed offsets for all m <= cap)
    p.region("rs1", TP * cap * SL * 2)
    p.region("fl1", TP * BLOCKS * 8)
    p.region("xs1", TP * cap * 8)
    p.region("ag1", cap * H * 2)
    p.region("agf1", TP * cap * 8)
    p.region("rs2", TP * cap * SL * 2)
    p.region("fl2", TP * BLOCKS * 8)
    p.region("xs2", TP * cap * 8)
    p.region("ag2", cap * H * 2)
    p.region("agf2", TP * cap * 8)

    # Local scratch regions (single-buffered on device; fixed offsets for all m <= cap)
    p.region("acc_o", MAX_KS_O * cap * H * 4, peer=False)
    p.region("res1", cap * SL * 2, peer=False)
    p.region("pdone1", cap_nb * CT * 8, peer=False)
    p.region("gu_part", MAX_KS_GU * cap * GU * 4, peer=False)
    p.region("gu_done", cap_gu_tm_ks * TN_GU * 8, peer=False)
    p.region("act", cap * I * 2, peer=False)
    p.region("act_done", cap_sr_bands * SILU_TILES_N * 8, peer=False)
    p.region("acc_d", MAX_KS_D * cap * H * 4, peer=False)
    p.region("pdone2", cap_nb * CT * 8, peer=False)

    p.stage("oproj", tmo * tno * go.ks, waits_on=("oproj",))
    p.stage("rs1_red", nb_o * ct_o, waits_on=("oproj",), all_ranks=True)
    p.stage("norm1", m, waits_on=("rs1_red", "norm1"), all_ranks=True)
    p.stage("gate_up", tm_gu * tn_gu * ggu.ks, waits_on=("norm1",), all_ranks=True)
    p.stage("silu_red", n_sr_bands * SILU_TILES_N, waits_on=("gate_up",))
    p.stage("down", tmd * tnd * gd.ks, waits_on=("silu_red", "down"))
    p.stage("rs2_red", nb_d * ct_d, waits_on=("down",), all_ranks=True)
    p.stage("norm2", m, waits_on=("rs2_red", "norm2"), all_ranks=True)
    p.stage("ag2_take", m, waits_on=("norm2",), all_ranks=True)
    return p.check()


def counters(m: int) -> int:
    """Number of int32 arrival counter words needed for ``m``."""
    go, _, gd, _ = gemm_configs(m)
    tmo, tno = (m + go.bm - 1) // go.bm, H // go.bn
    tmd, tnd = (m + gd.bm - 1) // gd.bm, H // gd.bn
    return (tmo * tno + tmd * tnd) * CNT_STRIDE


@flyc.jit
def _rs_add_piece(c, piece, m, rb, bn, res_in, res_stride, res_out, pdone, res_cm):
    """Sum TP partials for ``piece`` in rank order, add residual, store ``res_out``."""
    tid = c["tid"]
    q8 = bn // 8
    ct = SL // bn
    if tid < TP:
        c["poll"]([(c["fl_own"], tid * BLOCKS + piece, 1)])
    gpu.barrier()
    band, cj = piece // ct, piece % ct
    r_res, r_out, r_rs = rsrc(res_in), rsrc(res_out), rsrc(c["rs_own"].value)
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
            rv = fx.Vector(
                bo.buffer_load(
                    r_res,
                    (row * res_stride + col) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=res_cm,
                )
            )
            acc = None
            for src in range_constexpr(TP):
                cur = [v for e in range(4) for v in bf2_f32(got[src][e])]
                acc = cur if acc is None else [a + b for a, b in zip(acc, cur)]
            acc = [bf16_round(a) for a in acc]
            r_vals = [v for e in range(4) for v in bf2_f32(rv[e])]
            acc = [a + b for a, b in zip(acc, r_vals)]
            words = [
                bf16_pair(acc[2 * j], acc[2 * j + 1]).bitcast(fx.Int32)
                for j in range(4)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                r_out,
                (row * SL + col) // 2,
                cache_modifier=CM_DEV,
            )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](pdone, piece, fx.Int32(1))


@flyc.jit
def _rmsnorm_ag_row(c, row, m, rb, ct, res_slice, w_norm, eps, pdone, red):
    """Column-sharded RMSNorm of ``res_slice[row]`` + AllGather push into ``ag``."""
    tid = c["tid"]
    lane, wave = tid % 64, tid // 64
    rank = c["rank"]
    if tid < ct:
        c["poll"]([(pdone, (row // rb) * ct + tid, 1)])
    gpu.barrier()

    q8 = SL // 8  # 112
    upw = (q8 + WAVES - 1) // WAVES  # 14 (8 * 14 == 112 exactly)
    q = fx.min(wave * upw + lane, q8 - 1)
    live = (lane < upw) & ((wave * upw + lane) < q8)

    pv = fx.Vector(
        bo.buffer_load(
            rsrc(res_slice),
            (row * SL + 8 * q) // 2,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
    )
    xs = [x for e in range(4) for x in bf2_f32(pv[e])]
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
        got = c["poll"]([(c["xs_own"], src * m + row, 1) for src in range(TP)])
        total = got[0][0].bitcast(fx.Float32)
        for src in range_constexpr(1, TP):
            total = total + got[src][0].bitcast(fx.Float32)
        fx.ptr_store(total, red + WAVES)
    gpu.barrier()

    total_ss = fx.ptr_load(red + WAVES)
    inv_rms = hw_rsq(total_ss * fx.Float32(1.0 / H) + fx.Float32(eps))
    wv = fx.Vector(
        bo.buffer_load(rsrc(w_norm), (rank * SL + 8 * q) // 2, vec_width=4, dtype=T.i32)
    )
    ws = [w for e in range(4) for w in bf2_f32(wv[e])]
    out_words = [
        bf16_pair(
            xs[2 * j] * inv_rms * ws[2 * j],
            xs[2 * j + 1] * inv_rms * ws[2 * j + 1],
        ).bitcast(fx.Int32)
        for j in range(4)
    ]
    vec = fx.Vector.from_elements(out_words, fx.Int32)
    ags = [c["ag_of"](p) for p in range(TP)]
    if live:
        for p in range_constexpr(TP):
            bo.buffer_store(
                vec,
                rsrc(ags[p].value),
                (row * H + rank * SL + 8 * q) // 2,
                cache_modifier=CM_SYS,
            )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    coll.put_each_peer(c, [("agf", rank * m + row, fx.Int32(1))])


@flyc.jit
def _silu_mul_band(c, task, m, rb_s, bm_gu, ks_gu, gu_part, gu_done, act, act_done):
    """Reduce ``ks_gu`` f32 gate/up partials in order, apply SiLU(g) * u, store bf16."""
    tid = c["tid"]
    band_s = task // SILU_TILES_N
    nb_i = task % SILU_TILES_N
    mb = (band_s * rb_s) // bm_gu
    g_tile = mb * (2 * SILU_TILES_N) + nb_i
    u_tile = g_tile + SILU_TILES_N
    if tid < 2 * ks_gu:
        tile_id = (tid < ks_gu).select(g_tile, u_tile)
        sk_id = tid % ks_gu
        c["poll"]([(gu_done, tile_id * ks_gu + sk_id, 1)])
    gpu.barrier()

    r_gu = rsrc(gu_part)
    r_act = rsrc(act)
    q8 = SILU_TILE_N // 8  # 16
    for u in range(tid, rb_s * q8, THREADS):
        row = band_s * rb_s + u // q8
        col = nb_i * SILU_TILE_N + 8 * (u % q8)
        if row < m:
            g_acc = None
            u_acc = None
            for sk in range_constexpr(ks_gu):
                base_g = sk * m * GU + row * GU + col
                gv0 = fx.Vector(
                    bo.buffer_load(
                        r_gu, base_g, vec_width=4, dtype=T.f32, cache_modifier=CM_DEV
                    )
                )
                gv1 = fx.Vector(
                    bo.buffer_load(
                        r_gu,
                        base_g + 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CM_DEV,
                    )
                )
                uv0 = fx.Vector(
                    bo.buffer_load(
                        r_gu,
                        base_g + I,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CM_DEV,
                    )
                )
                uv1 = fx.Vector(
                    bo.buffer_load(
                        r_gu,
                        base_g + I + 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CM_DEV,
                    )
                )
                g_cur = [gv0[e] for e in range(4)] + [gv1[e] for e in range(4)]
                u_cur = [uv0[e] for e in range(4)] + [uv1[e] for e in range(4)]
                g_acc = (
                    g_cur if g_acc is None else [a + b for a, b in zip(g_acc, g_cur)]
                )
                u_acc = (
                    u_cur if u_acc is None else [a + b for a, b in zip(u_acc, u_cur)]
                )
            g_bf = [bf16_round(g_acc[e]) for e in range(8)]
            u_bf = [bf16_round(u_acc[e]) for e in range(8)]
            out_vals = [
                g_bf[e]
                * (
                    fx.Float32(1.0)
                    / (fx.Float32(1.0) + hw_exp2(g_bf[e] * fx.Float32(-LOG2E)))
                )
                * u_bf[e]
                for e in range(8)
            ]
            words = [
                bf16_pair(out_vals[2 * j], out_vals[2 * j + 1]).bitcast(fx.Int32)
                for j in range(4)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                r_act,
                (row * I + col) // 2,
                cache_modifier=CM_DEV,
            )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](act_done, band_s * SILU_TILES_N + nb_i, fx.Int32(1))


def build_draft_post_mlp(
    m: int,
    *,
    launches: int = 5,
    eps: float = EPS,
    layout_m: int = 0,
    fault_site: int = 0,
    fault_after: int = 0,
):
    """Build ``draft_post_mlp`` for ``m`` rows; returns ``(launch, plan)``."""
    layout_m = _validate_layout_m(m, layout_m)
    key = (m, launches, float(eps), layout_m, fault_site, fault_after)
    if key in _BUILDS:
        return _BUILDS[key]
    keyed = key_tuple(
        {
            "m": m,
            "launches": launches,
            "eps": float(eps),
            "layout_m": layout_m,
            "fault_site": fault_site,
            "fault_after": fault_after,
        },
        SOURCES,
    )
    go, ggu, gd, rb_s = gemm_configs(m)
    pl = plan(m, layout_m=layout_m)
    offs, half = pl.peer_offsets
    soffs, _ = pl.scratch_offsets
    fo = 2 * half

    offs1 = {
        "rs": offs["rs1"],
        "fl": offs["fl1"],
        "xs": offs["xs1"],
        "ag": offs["ag1"],
        "agf": offs["agf1"],
    }
    offs2 = {
        "rs": offs["rs2"],
        "fl": offs["fl2"],
        "xs": offs["xs2"],
        "ag": offs["ag2"],
        "agf": offs["agf2"],
    }

    kto, kt_gu, ktd = KO // go.ks, H // ggu.ks, I // gd.ks
    assert kto % BK == 0 and kt_gu % BK == 0 and ktd % BK == 0
    assert kt_gu % SL == 0
    nown_gu = kt_gu // SL

    tmo, tno = (m + go.bm - 1) // go.bm, H // go.bn
    tm_gu, tn_gu = (m + ggu.bm - 1) // ggu.bm, GU // ggu.bn
    tmd, tnd = (m + gd.bm - 1) // gd.bm, H // gd.bn
    n_o = tmo * tno * go.ks
    n_gu = tm_gu * tn_gu * ggu.ks
    n_d = tmd * tnd * gd.ks
    cnt_d_off = tmo * tno * CNT_STRIDE * 4

    rb_o, ct_o = go.bm // go.ks, SL // go.bn
    rb_d, ct_d = gd.bm // gd.ks, SL // gd.bn
    nb_o = (m + rb_o - 1) // rb_o
    nb_d = (m + rb_d - 1) // rb_d
    n_sr_bands = (m + rb_s - 1) // rb_s
    n_sr = n_sr_bands * SILU_TILES_N

    gems = (go, ggu, gd)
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

    name = f"k31_draft_post_mlp_m{m}_c{layout_m}_l{launches}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def draft_post_mlp_kernel(
        attn_out: Int64,
        w_o: Int64,
        res_in: Int64,
        res_stride: Int32,
        w_post: Int64,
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

            acc_o = scratch + fx.Int64(soffs["acc_o"])
            res1 = scratch + fx.Int64(soffs["res1"])
            pdone1 = sreg(scratch, soffs["pdone1"], "pdone1")
            gu_part = scratch + fx.Int64(soffs["gu_part"])
            gu_done = sreg(scratch, soffs["gu_done"], "gu_done")
            act = scratch + fx.Int64(soffs["act"])
            act_done = sreg(scratch, soffs["act_done"], "act_done")
            acc_d = scratch + fx.Int64(soffs["acc_d"])
            pdone2 = sreg(scratch, soffs["pdone2"], "pdone2")
            cnt_d = cnt + fx.Int64(cnt_d_off)

            # Stage 1: o_proj -> merge -> push rs1 + fl1
            for task in range(bid, n_o, BLOCKS):
                sk = task % go.ks
                tile = task // go.ks
                m0 = (tile // tno) * go.bm
                n0 = (tile % tno) * go.bn
                mma_tile(
                    tid,
                    attn_out,
                    KO,
                    m,
                    m0,
                    w_o,
                    KO,
                    H,
                    n0,
                    sk * kto,
                    kto,
                    go.bm,
                    go.bn,
                    go.wm,
                    go.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    dev_emit(acc_o + fx.Int64(sk) * (m * H * 4), H, n0, m, H, True),
                    DEPTH,
                    None,
                    cl,
                )
                _arrive_all(tid, cnt, tile, go.ks, slot, stride=CNT_STRIDE)
                piece = ((m0 + sk * rb_o) // rb_o) * ct_o + (n0 % SL) // go.bn
                _push_band_flag(
                    c1,
                    acc_o,
                    m,
                    H,
                    m0 + sk * rb_o,
                    rb_o,
                    n0,
                    go.bn,
                    go.ks,
                    "part",
                    SL,
                    piece,
                )

            # Stage 2: rs1_red + residual -> res1 [m, SL]
            for piece in range(bid, nb_o * ct_o, BLOCKS):
                _rs_add_piece(
                    c1, piece, m, rb_o, go.bn, res_in, res_stride, res1, pdone1, CM_DEV
                )

            # Stage 3: post_attention_layernorm + AG -> ag1 [m, H] + agf1
            for row in range(bid, m, BLOCKS):
                _rmsnorm_ag_row(c1, row, m, rb_o, ct_o, res1, w_post, eps, pdone1, red)

            # Stage 4: gate_up_proj -> gu_part + gu_done
            x_ag1 = c1["ag_own"].value
            for task in range(bid, n_gu, BLOCKS):
                sk = task % ggu.ks
                tile = task // ggu.ks
                m0 = (tile // tn_gu) * ggu.bm
                n0 = (tile % tn_gu) * ggu.bn
                rows = fx.min(m0 + ggu.bm, m) - m0
                j0 = (sk * kt_gu) // SL
                for i in range(tid, rows * nown_gu, THREADS):
                    c1["poll"](
                        [(c1["agf_own"], (j0 + i % nown_gu) * m + m0 + i // nown_gu, 1)]
                    )
                gpu.barrier()
                mma_tile(
                    tid,
                    x_ag1,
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
                    CM_SYS,
                )
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == 0:
                    c1["put"](gu_done, tile * ggu.ks + sk, fx.Int32(1))

            # Stage 5: silu_red -> act [m, I] + act_done
            for task in range(bid, n_sr, BLOCKS):
                _silu_mul_band(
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
                ni_lo = (sk * ktd) // SILU_TILE_N
                ni_hi = ((sk + 1) * ktd - 1) // SILU_TILE_N
                nni = ni_hi - ni_lo + 1
                nwait = nbands * nni
                if tid < nwait:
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
                _arrive_all(tid, cnt_d, tile, gd.ks, slot, stride=CNT_STRIDE)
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

            # Stage 7: rs2_red + res1 -> res_out [m, SL]
            for piece in range(bid, nb_d * ct_d, BLOCKS):
                _rs_add_piece(
                    c2,
                    piece,
                    m,
                    rb_d,
                    gd.bn,
                    res1,
                    fx.Int32(SL),
                    res_out,
                    pdone2,
                    CM_DEV,
                )

            # Stage 8: next_norm + AG -> ag2 [m, H] + agf2
            for row in range(bid, m, BLOCKS):
                _rmsnorm_ag_row(
                    c2, row, m, rb_d, ct_d, res_out, w_next, eps, pdone2, red
                )

            # Stage 9: wait all peers' ag2 flags and copy ag2 -> h_out [m, H]
            r_ag2 = rsrc(c2["ag_own"].value)
            r_ho = rsrc(h_out)
            h_q8 = H // 8  # 896
            for row in range(bid, m, BLOCKS):
                if tid < TP:
                    c2["poll"]([(c2["agf_own"], tid * m + row, 1)])
                gpu.barrier()
                for u in range(tid, h_q8, THREADS):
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
        w_o: Int64,
        res_in: Int64,
        res_stride: Int32,
        w_post: Int64,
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
        draft_post_mlp_kernel(
            attn_out,
            w_o,
            res_in,
            res_stride,
            w_post,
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
