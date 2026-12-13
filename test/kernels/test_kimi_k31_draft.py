# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 DSpark post-attention and MLP launches at TP8 on gfx950."""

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

from sgl_amd_mono.kimi_k31 import draft
from sgl_amd_mono.kimi_k31.gfx950 import draft_post_mlp as dpm

HIP_ILLEGAL_ADDRESS_EXIT = 70

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < draft.TP
    or not torch.version.hip
    or any(
        not torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx950:")
        for rank in range(draft.TP)
    ),
    reason="requires eight gfx950 GPUs",
)


def _layer(out, gate_up, down, post, norm):
    def module(weight):
        return SimpleNamespace(weight=weight)

    return SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=module(out)),
        mlp=SimpleNamespace(gate_up_proj=module(gate_up), down_proj=module(down)),
        post_attention_layernorm=module(post),
        input_layernorm=module(norm),
    )


def _weights(rank, device, checkpoint):
    if checkpoint is None:
        shard = torch.Generator(device=device).manual_seed(113 + rank)
        shared = torch.Generator(device=device).manual_seed(100)

        def norm():
            return 1 + randn(shared, dpm.H, scale=0.1)

        layers = [
            _layer(
                randn(shard, dpm.H, dpm.KO, scale=0.01),
                randn(shard, dpm.GU, dpm.H, scale=0.01),
                randn(shard, dpm.H, dpm.I, scale=0.01),
                norm(),
                norm(),
            )
            for _ in range(draft.NUM_LAYERS)
        ]
        return layers, norm()

    from safetensors import safe_open

    layers = []
    with safe_open(checkpoint, framework="pt") as weights:
        for index in range(draft.NUM_LAYERS):

            def load(name, axis=None):
                tensor = weights.get_tensor(f"layers.{index}.{name}.weight")
                if axis is not None:
                    tensor = tensor.chunk(draft.TP, dim=axis)[rank]
                return tensor.contiguous().to(device)

            layers.append(
                _layer(
                    load("self_attn.o_proj", 1),
                    torch.cat([load("mlp.gate_proj", 0), load("mlp.up_proj", 0)]),
                    load("mlp.down_proj", 1),
                    load("post_attention_layernorm"),
                    load("input_layernorm"),
                )
            )
        return layers, weights.get_tensor("norm.weight").to(device)


def _inputs(rank, device, rows):
    shared = torch.Generator(device=device).manual_seed(42 + rows)
    shard = torch.Generator(device=device).manual_seed(1024 + rank + rows)
    return randn(shared, rows, dpm.H), randn(shard, draft.NUM_LAYERS, rows, dpm.KO)


def _reference(layers, final, residual, attention):
    hidden = []
    for index, layer in enumerate(layers):
        partial = F.linear(attention[index], layer.self_attn.o_proj.weight)
        residual = residual + all_reduce_fp32(partial)
        post = rms(residual, layer.post_attention_layernorm.weight, dpm.EPS).to(BF)
        gate, up = F.linear(post, layer.mlp.gate_up_proj.weight).chunk(2, dim=-1)
        activated = (F.silu(gate.float()) * up.float()).to(BF)
        partial = F.linear(activated, layer.mlp.down_proj.weight)
        residual = residual + all_reduce_fp32(partial)
        weight = (
            layers[index + 1].input_layernorm.weight
            if index + 1 < len(layers)
            else final
        )
        hidden.append(rms(residual, weight, dpm.EPS).to(BF))
    return torch.stack(hidden)


def _launch(runner, residual, attention):
    runner.begin_step()
    stream = torch.cuda.current_stream()
    outputs = []
    for index in range(draft.NUM_LAYERS):
        output = runner.launch_layer(
            index, len(residual), attention[index], residual, stream
        )
        outputs.append(output.clone())
    return torch.stack(outputs)


def _check(runner, layers, final, widths):
    captures = {}
    bounds = draft.DRAFT_NUMERICS.bounds
    for rows in widths:
        inputs = _inputs(runner.rank, runner.device, rows)
        expected = _reference(layers, final, *inputs)
        eager = _launch(runner, *inputs)
        peer = eager.clone()
        dist.broadcast(peer, src=0)
        assert torch.equal(peer.view(torch.uint8), eager.view(torch.uint8)), rows
        assert torch.isfinite(eager).all() and torch.isfinite(expected).all(), rows
        cosine = min(map(cos, eager, expected))
        error = max(map(rel, eager, expected))
        if runner.rank == 0:
            print(f"{rows=} {cosine=:.8f} rel={error:.8f}", flush=True)
        assert cosine >= bounds["draft_post_mlp.hidden.cosine"], (rows, cosine)
        assert error <= bounds["draft_post_mlp.hidden.rel"], (rows, error)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = _launch(runner, *inputs)
        captures[rows] = graph, inputs, eager, replay

    for rows in (*reversed(widths), *widths):
        graph, inputs, eager, replay = captures[rows]
        replay.fill_(float("nan"))
        graph.replay()
        assert torch.equal(replay.view(torch.uint8), eager.view(torch.uint8)), rows
    if runner.rank == 0:
        print(f"Matched {len(widths)} widths and {2 * len(widths)} replays", flush=True)


def _worker():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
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
    widths = tuple(args.rows or draft.DRAFT_WIDTHS)
    layers, final = _weights(rank, device, args.checkpoint)
    runner = draft.DraftRunner(
        layers,
        final,
        widths,
        rank,
        draft.TP,
        group,
        device,
        6.0 if args.progress else 30.0,
    )
    if args.progress:
        inputs = _inputs(rank, device, widths[0])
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


def test_draft_parity_and_graph_replay():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            "--master-port=29617",
            "--nproc-per-node=8",
            __file__,
        ],
        check=True,
        timeout=1800,
    )


@pytest.mark.parametrize("fault", ["", "1:1:2"], ids=["clean", "stall"])
def test_draft_guard(tmp_path, fault):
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
                        "7",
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
