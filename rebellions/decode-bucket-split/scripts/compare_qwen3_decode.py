"""Qwen3 decode bucket comparison on a single NPU using AsyncRuntime."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
from optimum.rbln import RBLNQwen3ForCausalLM
from transformers import AutoTokenizer

from compare_decode_async import async_forward, create_async_runtimes
from vllm_rbln.model_executor.models.optimum.base import ModelInputForRBLN
from vllm_rbln.model_executor.models.optimum.decoder_only import RBLNOptimumForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--batch", type=int, default=17)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 12:
        parser.error("--rounds must be between 1 and 12")
    config = json.loads((args.artifacts / "rbln_config.json").read_text())
    buckets = sorted(config["decoder_batch_sizes"])
    if buckets not in ([1, 4, 16, 17, 32], [1, 16, 64], [1, 2, 32, 64]):
        parser.error("Expected compiled buckets [1,4,16,17,32] or [1,16,64]")
    from vllm_rbln.utils.optimum.bucket import plan_decode_buckets

    plan = plan_decode_buckets(args.batch, tuple(b for b in buckets if b != 17))
    seq_mode = "sequential" + "_".join(map(str, plan))
    async_mode = "async" + "_".join(map(str, plan))
    max_batch = max(buckets)
    baseline_mode = f"single{max_batch}"
    if not 0 <= args.warmup < args.steps or not args.context >= 1:
        parser.error("Invalid warmup, steps, or context")
    if args.context + args.steps > config["max_seq_len"]:
        parser.error("Context plus steps exceeds compiled sequence length")
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    texts = [
        f"Request {row}. Explain how a computer executes a program. "
        "Instructions and data are stored in memory. The processor reads "
        "instructions, performs arithmetic, and writes results back to memory. "
        "Caches reduce the time spent waiting for frequently used data. "
        for row in range(args.batch)
    ]
    sequence_len = args.context + args.steps
    token_rows = []
    for text in texts:
        chunk = tokenizer.encode(text, add_special_tokens=False)
        repeats = (sequence_len + len(chunk) - 1) // len(chunk)
        token_rows.append((chunk * repeats)[:sequence_len])
    tokens = torch.tensor(token_rows)
    print("Loading shared async runtimes", flush=True)
    with patch.object(
        RBLNQwen3ForCausalLM, "_create_runtimes", classmethod(create_async_runtimes)
    ):
        compiled = RBLNQwen3ForCausalLM.from_pretrained(
            args.artifacts, export=False, rbln_create_runtimes=True
        )
    wrapper = RBLNOptimumForCausalLM.__new__(RBLNOptimumForCausalLM)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = compiled
    wrapper.attn_impl = compiled.get_attn_impl()
    wrapper.use_multiple_decoder = True
    wrapper.decoder_batch_size = max_batch
    wrapper.available_blocks = torch.arange(
        config["kvcache_num_blocks"], dtype=torch.int16
    )
    blocks = torch.arange(1, args.batch + 1).view(args.batch, 1)
    modes = (
        (baseline_mode,)
        + (("exact17",) if 17 in buckets else ())
        + (seq_mode, async_mode)
    )
    times = {mode: [] for mode in modes}
    round_medians = {mode: [] for mode in modes}
    quality = {
        mode: dict(
            max_abs_error=0.0,
            allclose=True,
            top1_matches=0,
            top1_total=0,
            max_relative_l2=0.0,
        )
        for mode in modes
    }
    traces = {}
    reference = None
    seq_reference = None
    async_seq_exact = True
    orders = [
        modes[i % len(modes) :] + modes[: i % len(modes)] for i in range(args.rounds)
    ]
    for round_index, order in enumerate(orders):
        for mode in order:
            print(f"Round {round_index + 1}/{args.rounds}: {mode}", flush=True)
            wrapper.decoder_batch_sizes = (
                (17, max_batch)
                if mode == "exact17"
                else tuple(b for b in buckets if b != 17)
            )
            for decoder in compiled.decoders.values():
                decoder.runtime.deferred = mode == async_mode
                decoder.runtime.events = None
            os.environ["VLLM_RBLN_SPLIT_DECODE_BATCH"] = (
                "1" if mode == seq_mode else "0"
            )
            for row in range(args.batch):
                wrapper(
                    ModelInputForRBLN(
                        input_tokens=tokens[row : row + 1, : args.context],
                        input_positions=torch.arange(args.context).view(1, -1),
                        block_tables=blocks[row : row + 1],
                        running_requests_ids=[],
                        finished_requests_ids=[],
                        is_prompt=True,
                        dummy_block=0,
                    )
                )
            outputs, elapsed = [], []
            for step in range(args.steps):
                events = [] if step == 0 else None
                for decoder in compiled.decoders.values():
                    decoder.runtime.events = events
                pos = args.context + step
                inputs = ModelInputForRBLN(
                    input_tokens=tokens[:, pos : pos + 1],
                    input_positions=torch.full((args.batch, 1), pos),
                    block_tables=blocks,
                    running_requests_ids=[],
                    finished_requests_ids=[],
                    dummy_block=0,
                )
                start = time.perf_counter_ns()
                output = (
                    async_forward(wrapper, inputs, events, plan=plan)
                    if mode == async_mode
                    else wrapper(inputs)
                )
                duration = (time.perf_counter_ns() - start) / 1e6
                outputs.append(output.clone())
                if step >= args.warmup:
                    elapsed.append(duration)
                if events is not None:
                    traces[mode] = events
            if reference is None:
                assert mode == baseline_mode
                reference = outputs
            if mode == seq_mode and seq_reference is None:
                seq_reference = outputs
            for index, (expected, actual) in enumerate(
                zip(reference, outputs, strict=True)
            ):
                if not torch.isfinite(actual).all():
                    raise RuntimeError(f"Nonfinite logits: {mode}")
                a, b = actual.float(), expected.float()
                q = quality[mode]
                q["allclose"] &= torch.allclose(a, b, atol=1e-2, rtol=1e-2)
                difference = (a - b).abs()
                error = difference.max().item()
                if error > q["max_abs_error"]:
                    flat = difference.argmax().item()
                    coord = list(torch.unravel_index(torch.tensor(flat), a.shape))
                    coord = [int(x) for x in coord]
                    q["worst_difference"] = dict(
                        step=index,
                        index=coord,
                        actual=a.flatten()[flat].item(),
                        baseline=b.flatten()[flat].item(),
                    )
                    q["max_abs_error"] = error
                q["max_relative_l2"] = max(
                    q["max_relative_l2"], ((a - b).norm() / b.norm()).item()
                )
                q["top1_matches"] += (a.argmax(-1) == b.argmax(-1)).sum().item()
                q["top1_total"] += a.shape[0]
                if mode == async_mode:
                    async_seq_exact &= torch.equal(actual, seq_reference[index])
            times[mode].extend(elapsed)
            round_medians[mode].append(statistics.median(elapsed))
            if args.diagnostics:
                torch.save(outputs, args.artifacts / f"diagnostic_{mode}.pt")
    expected_traces = {
        baseline_mode: [
            f"submit:decoder_batch_{max_batch}",
            f"wait:decoder_batch_{max_batch}",
        ],
        seq_mode: [
            event
            for size in plan
            for event in (f"submit:decoder_batch_{size}", f"wait:decoder_batch_{size}")
        ],
        async_mode: [f"submit:decoder_batch_{size}" for size in plan]
        + [f"wait:decoder_batch_{size}" for size in plan],
    }
    if "exact17" in modes:
        expected_traces["exact17"] = [
            "submit:decoder_batch_17",
            "wait:decoder_batch_17",
        ]
    assert traces == expected_traces
    report = dict(
        model=args.artifacts.name,
        dtype=config["dtype"],
        max_seq_len=config["max_seq_len"],
        context=args.context,
        steps=args.steps,
        warmup=args.warmup,
        rounds=args.rounds,
        batch=args.batch,
        compiled_buckets=buckets,
        mode_orders=orders,
        traces=traces,
        input_kind="Fixed teacher-forced natural text, distinct request prefixes",
        note="All modes use AsyncRuntime parallel=1. CPU preprocessing, input/output "
        "copies, submission and waits included; prefill excluded.",
        async_vs_sequential_bitwise_equal=async_seq_exact,
        results={
            mode: dict(
                median_ms=statistics.median(values),
                p95_ms=sorted(values)[int(0.95 * (len(values) - 1))],
                samples=len(values),
                round_medians_ms=round_medians[mode],
                **quality[mode],
                raw_ms=values,
            )
            for mode, values in times.items()
        },
    )
    suffix = "_diagnostic" if args.diagnostics else ""
    path = (
        args.artifacts
        / f"qwen3_compare_batch{args.batch}_context{args.context}_steps{args.steps}{suffix}.json"
    )
    path.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                **report,
                "results": {
                    mode: {k: v for k, v in result.items() if k != "raw_ms"}
                    for mode, result in report["results"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
