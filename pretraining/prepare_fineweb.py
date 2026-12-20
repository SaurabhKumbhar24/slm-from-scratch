"""Tokenize FineWeb-Edu (sample-10BT) with our 32k BPE into uint16 shards.

Shard 0 is validation, the rest are training. Every document starts with <|endoftext|>.
Test small first:  python prepare_fineweb.py --shard_size 1000000 --max_tokens 5000000

--workers N encodes in N processes; documents stay in order, so the shards are the same as with one process.
--skip_docs / --first_shard continue an earlier run: the 2.5B tokens in shards 0000-0024 used 2,406,782 documents, so
    python prepare_fineweb.py --skip_docs 2406782 --first_shard 25 --max_tokens 2500000000 --workers 16
writes the next 2.5B tokens to shards 0025-0049.
"""
import argparse
import os
import sys
import time
from collections import deque
from multiprocessing import Pool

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


def _init_worker(path):
    global _tok, _eot
    _tok = Tokenizer.load(path)
    _eot = _tok.special_tokens["<|endoftext|>"]


def _encode_batch(texts):
    """[(tokens as uint16, text bytes)] for a list of documents."""
    out = [(np.array([_eot] + _tok.encode_ordinary(t), dtype=np.uint16), len(t.encode("utf-8"))) for t in texts]
    if len(_tok.cache) > CACHE_LIMIT:
        _tok.cache = {}
    return out


def encoded_docs(ds, tokenizer_path, workers, batch=128):
    """Yield (tokens, text bytes) per document, in dataset order."""
    if workers <= 1:
        _init_worker(tokenizer_path)
        for ex in ds:
            yield _encode_batch([ex["text"]])[0]
        return
    with Pool(workers, _init_worker, (tokenizer_path,)) as pool:
        pending, texts = deque(), []
        for ex in ds:
            texts.append(ex["text"])
            if len(texts) == batch:
                pending.append(pool.apply_async(_encode_batch, (texts,)))
                texts = []
                if len(pending) >= 4 * workers:                    # bounded queue: RAM stays flat
                    yield from pending.popleft().get()
        if texts:
            pending.append(pool.apply_async(_encode_batch, (texts,)))
        while pending:
            yield from pending.popleft().get()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard_size", type=int, default=100_000_000)
    p.add_argument("--max_tokens", type=int, default=2_500_000_000)
    p.add_argument("--out_dir", default=os.path.join(HERE, "data", "fineweb"))
    p.add_argument("--tokenizer", default=os.path.join(HERE, "..", "tokenizer", "fineweb_32k.json"))
    p.add_argument("--workers", type=int, default=1, help="encoding processes")
    p.add_argument("--skip_docs", type=int, default=0, help="documents already used by an earlier run")
    p.add_argument("--first_shard", type=int, default=0, help="index of the first shard written")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = Tokenizer.load(args.tokenizer)
    assert tok.vocab_size <= 2**16, "uint16 needs vocab <= 65,536"

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    if args.skip_docs:
        ds = ds.skip(args.skip_docs)

    buf = np.empty(args.shard_size, dtype=np.uint16)
    pos = 0            # filled part of buf
    shard_idx = args.first_shard
    total_tokens = 0
    total_bytes = 0
    n_docs = 0
    t0 = time.time()

    for arr, n_bytes in encoded_docs(ds, args.tokenizer, args.workers):
        if total_tokens + len(arr) > args.max_tokens:          # stop exactly at max_tokens
            arr = arr[: args.max_tokens - total_tokens]
        total_tokens += len(arr)
        total_bytes += n_bytes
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
    print(f"done: {n_docs:,} docs, {total_tokens:,} tokens in {shard_idx - args.first_shard} shards, "
          f"{total_bytes / 1e6:,.0f} MB text, {total_bytes / total_tokens:.3f} bytes/token, "
          f"{dt:.0f}s ({total_bytes / 1e6 / dt:.2f} MB/s)")


if __name__ == "__main__":
    main()
