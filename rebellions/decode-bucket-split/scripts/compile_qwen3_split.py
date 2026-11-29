"""Compile a local Qwen3 model with configurable decode buckets."""

import argparse
from pathlib import Path

import torch
from optimum.rbln import RBLNQwen3ForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--buckets", type=int, nargs="+", default=[1, 4, 16, 17, 32])
    args = parser.parse_args()
    buckets = sorted(set(args.buckets))
    if buckets[0] <= 0:
        parser.error("Bucket sizes must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be empty to avoid overwriting compiled artifacts")
    model = RBLNQwen3ForCausalLM.from_pretrained(
        args.source,
        export=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        model_save_dir=args.output,
        rbln_config=dict(
            batch_size=max(buckets),
            decoder_batch_sizes=buckets,
            max_seq_len=args.max_seq_len,
            prefill_chunk_size=128,
            attn_impl="eager",
            kvcache_block_size=args.max_seq_len,
            kvcache_num_blocks=max(buckets) + 1,
            dtype="bfloat16",
            create_runtimes=False,
        ),
    )
    print("Compiled buckets:", model.rbln_config.decoder_batch_sizes, flush=True)
    (args.output / "COMPILE_COMPLETE").write_text("Qwen3 BF16\n")


if __name__ == "__main__":
    main()
