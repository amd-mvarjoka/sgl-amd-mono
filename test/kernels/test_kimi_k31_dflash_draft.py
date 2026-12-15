# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 DFLASH draft launches (output convolutions, MLP convolution and MLP)
at TP8 on gfx950, against SGLang's ``_grouped_conv`` arithmetic and its layers."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from kimi_k3.check_common import BF, all_reduce_fp32, cos, randn, rel, rms

from sgl_amd_mono.kimi_k31 import dflash_draft as draft
from sgl_amd_mono.kimi_k31.gfx950 import dflash_draft_post as ddp

HIP_ILLEGAL_ADDRESS_EXIT = 70
# --speculative-num-draft-tokens of the Kimi-K3.1 DFLASH runs, and the checkpoint's
BLOCKS = (6, 5)

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < draft.TP
    or not torch.version.hip
    or any(
        not torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx950:")
        for rank in range(draft.TP)
    ),
    reason="requires eight gfx950 GPUs",
)


def _widths(block):
    widths = [w for w in draft.DRAFT_WIDTHS if w % block == 0]
    if os.environ.get("MONO_CI_QUICK_KERNELS"):
        # one block, two (the first row reading the row before it across a block
        # edge), and the row limit
        return tuple(dict.fromkeys((widths[0], widths[1], widths[-1])))
    return tuple(widths)


def _module(**fields):
    return SimpleNamespace(**fields)


def _weights(rank, device):
    shard = torch.Generator(device=device).manual_seed(113 + rank)
    shared = torch.Generator(device=device).manual_seed(100)

    def norm():
        return _module(weight=1 + randn(shared, ddp.H, scale=0.1))

    def conv():
        # training starts at tap 0 = 1, the other taps 0 (DFlashGroupedConv)
        base = randn(shared, 2, ddp.TAPS, ddp.H, scale=0.05, dtype=torch.float32)
        base[:, 0] += 1
        return _module(
            base_kernel=base.to(BF),
            kernel_projection=_module(
                weight=randn(shared, ddp.NKP, ddp.H, scale=0.001)
            ),
        )

    layers = [
        _module(
            attention_conv=conv(),
            mlp_conv=conv(),
            mlp=_module(
                gate_up_proj=_module(weight=randn(shard, ddp.GU, ddp.H, scale=0.01)),
                down_proj=_module(weight=randn(shard, ddp.H, ddp.I, scale=0.01)),
            ),
            post_attention_layernorm=norm(),
            input_layernorm=norm(),
        )
        for _ in range(draft.NUM_LAYERS)
    ]
    return layers, norm().weight


def _inputs(device, rows):
    """The embeddings, each layer's all-reduced attention output and its attention
    convolution's projection ``[rows, side, tap, group]``: the same on every rank."""
    shared = torch.Generator(device=device).manual_seed(42 + rows)
    return (
        randn(shared, rows, ddp.H),
        randn(shared, draft.NUM_LAYERS, rows, ddp.H),
        randn(shared, draft.NUM_LAYERS, rows, 2, ddp.TAPS, ddp.G, scale=0.05),
    )


def _conv(x, delta, base, block):
    """SGLang's ``_grouped_conv`` in FP32, rounded once as its inductor build does."""
    blocks = x.float().unflatten(-1, (ddp.G, ddp.GS))
    coef = base.float().view(1, ddp.TAPS, ddp.G, ddp.GS) + delta.float().unsqueeze(-1)
    out = coef[:, 0] * blocks
    position = torch.arange(x.shape[0], device=x.device) % block
    for tap in range(1, ddp.TAPS):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((position >= tap).view(-1, 1, 1), shifted, 0)
        out = out + coef[:, tap] * shifted
    return out.flatten(-2).to(BF)


def _add(x, residual):
    return (x.float() + residual.float()).to(BF)


def _reference(layers, final, block, residual, attention, projection):
    hidden = []
    for index, layer in enumerate(layers):
        conv_a, conv_m = layer.attention_conv, layer.mlp_conv
        out = _conv(
            attention[index], projection[index][:, 1], conv_a.base_kernel[1], block
        )
        residual = _add(out, residual)
        post = rms(residual, layer.post_attention_layernorm.weight, ddp.EPS).to(BF)
        coef = F.linear(post, conv_m.kernel_projection.weight).unflatten(
            -1, (2, ddp.TAPS, ddp.G)
        )
        x = _conv(post, coef[:, 0], conv_m.base_kernel[0], block)
        gate, up = F.linear(x, layer.mlp.gate_up_proj.weight).chunk(2, dim=-1)
        activated = (F.silu(gate.float()) * up.float()).to(BF)
        mlp = all_reduce_fp32(F.linear(activated, layer.mlp.down_proj.weight))
        residual = _add(_conv(mlp, coef[:, 1], conv_m.base_kernel[1], block), residual)
        weight = (
            layers[index + 1].input_layernorm.weight
            if index + 1 < len(layers)
            else final
        )
        hidden.append(rms(residual, weight, ddp.EPS).to(BF))
    return torch.stack(hidden)


def _launch(runner, residual, attention, projection):
    runner.begin_step()
    stream = torch.cuda.current_stream()
    outputs = []
    for index in range(draft.NUM_LAYERS):
        output = runner.launch_layer(
            index,
            len(residual),
            attention[index],
            projection[index][:, 1],
            residual,
            stream,
        )
        outputs.append(output.clone())
    return torch.stack(outputs)


def _check(runner, layers, final, widths):
    captures = {}
    bounds = draft.DRAFT_NUMERICS.bounds
    for rows in widths:
        inputs = _inputs(runner.device, rows)
        expected = _reference(layers, final, runner.block_size, *inputs)
        eager = _launch(runner, *inputs)
        peer = eager.clone()
        dist.broadcast(peer, src=0)
        assert torch.equal(peer.view(torch.uint8), eager.view(torch.uint8)), rows
        assert torch.isfinite(eager).all() and torch.isfinite(expected).all(), rows
        cosine = min(map(cos, eager, expected))
        error = max(map(rel, eager, expected))
        if runner.rank == 0:
            print(
                f"block={runner.block_size} {rows=} {cosine=:.8f} rel={error:.8f}",
                flush=True,
            )
        assert cosine >= bounds["dflash_draft_post.hidden.cosine"], (rows, cosine)
        assert error <= bounds["dflash_draft_post.hidden.rel"], (rows, error)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = _launch(runner, *inputs)
        captures[rows] = graph, eager, replay

    for rows in (*reversed(widths), *widths):
        graph, eager, replay = captures[rows]
        replay.fill_(float("nan"))
        graph.replay()
        assert torch.equal(replay.view(torch.uint8), eager.view(torch.uint8)), rows
    if runner.rank == 0:
        print(f"Matched {len(widths)} widths and {2 * len(widths)} replays", flush=True)


def _worker():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=BLOCKS[0])
    parser.add_argument("--rows", type=int, nargs="+", choices=draft.DRAFT_WIDTHS)
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if args.progress:
        dist.init_process_group(
            "gloo",
            init_method=(args.progress / "init").as_uri(),
            rank=rank,
            world_size=draft.TP,
        )
        group = dist.group.WORLD
    else:
        dist.init_process_group("nccl")
        group = dist.new_group(backend="gloo")
    assert dist.get_world_size() == draft.TP
    widths = tuple(args.rows or _widths(args.block))
    layers, final = _weights(rank, device)
    runner = draft.DraftRunner(
        layers,
        final,
        widths,
        args.block,
        rank,
        draft.TP,
        group,
        device,
        6.0 if args.progress else 30.0,
    )
    if args.progress:
        inputs = _inputs(device, widths[0])
        _launch(runner, *inputs)
        torch.cuda.synchronize()
        dist.barrier()
        (args.progress / str(rank)).touch()
        try:
            _launch(runner, *inputs)
            torch.cuda.synchronize()
        except torch.AcceleratorError as error:
            if "hipErrorIllegalAddress" not in str(error):
                raise
            raise SystemExit(HIP_ILLEGAL_ADDRESS_EXIT) from error
        (args.progress / f"{rank}.completed").touch()
    else:
        _check(runner, layers, final, widths)
    dist.destroy_process_group()


@pytest.mark.parametrize("block", BLOCKS)
def test_dflash_draft_parity_and_graph_replay(block):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            f"--master-port={29627 + block}",
            "--nproc-per-node=8",
            __file__,
            "--block",
            str(block),
        ],
        check=True,
        timeout=1800,
    )


@pytest.mark.parametrize("fault", ["", "1:1:2"], ids=["clean", "stall"])
def test_dflash_draft_guard(tmp_path, fault):
    workers = []
    try:
        for rank in range(draft.TP):
            env = dict(
                os.environ,
                RANK=str(rank),
                WORLD_SIZE=str(draft.TP),
                SGLANG_AMD_MONO_FAULT_INJECT=fault,
                HSA_DISABLE_COREDUMP_ON_EXCEPTION="1",
            )
            workers.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "--progress",
                        str(tmp_path),
                        "--rows",
                        str(BLOCKS[0]),
                    ],
                    env=env,
                )
            )
        deadline = time.monotonic() + 420
        while any(worker.poll() is None for worker in workers):
            assert time.monotonic() < deadline, "a draft worker hung"
            if workers[1].poll() is not None:
                deadline = min(deadline, time.monotonic() + 21)
            time.sleep(0.1)
        for rank, worker in enumerate(workers):
            assert (tmp_path / str(rank)).exists(), (
                f"rank {rank} failed before injection"
            )
            completed = (tmp_path / f"{rank}.completed").exists()
            if fault:
                assert not completed, f"rank {rank} finished the stalled step"
                assert worker.returncode in (
                    HIP_ILLEGAL_ADDRESS_EXIT,
                    -signal.SIGABRT,
                    -signal.SIGSEGV,
                ), (rank, worker.returncode)
            else:
                assert completed, f"rank {rank} did not finish the clean step"
                assert worker.returncode == 0, (rank, worker.returncode)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()


if __name__ == "__main__":
    _worker()
