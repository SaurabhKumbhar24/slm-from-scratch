"""Tokenize FineWeb-Edu (sample-10BT) with our 32k BPE into uint16 shards.

Shard 0 is validation, the rest are training. Every document starts with <|endoftext|>.
Test small first:  python prepare_fineweb.py --shard_size 1000000 --max_tokens 5000000
"""
import argparse
import os
import sys
import time

import numpy as np
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tokenizer"))
from bpe import Tokenizer  # noqa: E402

CACHE_LIMIT = 1_000_000  # clear the encode cache past this many chunks (RAM)


def save_shard(out_dir, idx, arr):
    path = os.path.join(out_dir, f"fineweb_{idx:04d}.npy")
    np.save(path, arr)
    print(f"  wrote {path} ({len(arr):,} tokens, {'val' if idx == 0 else 'train'})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard_size", type=int, default=100_000_000)
    p.add_argument("--max_tokens", type=int, default=2_500_000_000)
    p.add_argument("--out_dir", default=os.path.join(HERE, "data", "fineweb"))
    p.add_argument("--tokenizer", default=os.path.join(HERE, "..", "tokenizer", "fineweb_32k.json"))
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = Tokenizer.load(args.tokenizer)
    eot = tok.special_tokens["<|endoftext|>"]
    assert tok.vocab_size <= 2**16, "uint16 needs vocab <= 65,536"

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    buf = np.empty(args.shard_size, dtype=np.uint16)
    pos = 0            # filled part of buf
    shard_idx = 0
    total_tokens = 0
    total_bytes = 0
    n_docs = 0
    t0 = time.time()

    for ex in ds:
        text = ex["text"]
        tokens = [eot] + tok.encode_ordinary(text)
        if total_tokens + len(tokens) > args.max_tokens:          # stop exactly at max_tokens
            tokens = tokens[: args.max_tokens - total_tokens]
        arr = np.array(tokens, dtype=np.uint16)
        total_tokens += len(arr)
        total_bytes += len(text.encode("utf-8"))
        n_docs += 1

        # copy into buf; when buf is full, save it and carry the overflow into the next shard
        start = 0
        while start < len(arr):
            n = min(args.shard_size - pos, len(arr) - start)
            buf[pos:pos + n] = arr[start:start + n]
            pos += n
            start += n
            if pos == args.shard_size:
                save_shard(args.out_dir, shard_idx, buf)
                shard_idx += 1
                pos = 0

        if len(tok.cache) > CACHE_LIMIT:
            tok.cache = {}

        if n_docs % 10_000 == 0:
            dt = time.time() - t0
            print(f"{n_docs:,} docs | {total_tokens / 1e6:,.1f}M tokens | "
                  f"{total_bytes / 1e6 / dt:.2f} MB/s | {total_bytes / total_tokens:.3f} bytes/token")

        if total_tokens >= args.max_tokens:
            break

    if pos > 0:                                                    # partial last shard
        save_shard(args.out_dir, shard_idx, buf[:pos].copy())
        shard_idx += 1

    dt = time.time() - t0
    print(f"done: {n_docs:,} docs, {total_tokens:,} tokens in {shard_idx} shards, "
          f"{total_bytes / 1e6:,.0f} MB text, {total_bytes / total_tokens:.3f} bytes/token, "
          f"{dt:.0f}s ({total_bytes / 1e6 / dt:.2f} MB/s)")


if __name__ == "__main__":
    main()
