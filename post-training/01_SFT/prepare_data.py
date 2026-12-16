import argparse
import os
import sys
from collections import Counter

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tokenizer"))
from bpe import Tokenizer

tok = Tokenizer.load(os.path.join(ROOT, "tokenizer", "fineweb_32k.json"))

EOT = tok.special_tokens["<|endoftext|>"]
IM_START = tok.special_tokens["<|im_start|>"]
IM_END = tok.special_tokens["<|im_end|>"]
NEWLINE = tok.encode_ordinary("\n")


def format_chat(messages):
    ids = []       
    mask = []
    def add(tokens, m):
        ids.extend(tokens)
        mask.extend([m]*len(tokens))
    add([EOT],0)
    for message in messages:
        if message["role"] == "assistant":
            train = 1
        else:
            train = 0
        add([IM_START],0)
        add(tok.encode_ordinary(message["role"] + "\n"), 0)
        add(tok.encode_ordinary(message["content"]), train)
        add([IM_END],train) 
        add(NEWLINE,0)
    return ids,mask


def fit_chat(messages, max_len):
    """Longest prefix of whole turns, ending on an assistant turn, that fits in max_len.
    Returns (ids, mask, truncated), or (None, None, False) if even the first answer is too long."""
    while messages and messages[-1]["role"] != "assistant":  # a trailing user turn trains nothing
        messages = messages[:-1]
    if not messages:
        return None, None, False
    ids, mask = format_chat(messages)
    if len(ids) <= max_len:
        return ids, mask, False
    for k in range(len(messages) - 1, 0, -1):
        if messages[k - 1]["role"] != "assistant":
            continue
        ids, mask = format_chat(messages[:k])
        if len(ids) <= max_len:
            return ids, mask, True
    return None, None, False


def prepare_split(split, max_len, out_dir, limit=None):
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    kept, lengths = [], []
    kept_mask = []
    roles, sources = Counter(), Counter()
    dropped = truncated = 0
    for row in tqdm(ds, desc=split):
        lengths.append(len(format_chat(row["messages"])[0]))
        ids, mask, was_cut = fit_chat(row["messages"], max_len)
        if ids is None:
            dropped += 1
            continue
        truncated += was_cut
        roles.update(m["role"] for m in row["messages"])
        sources[row["source"]] += 1
        kept.append(np.array(ids, dtype=np.uint16))
        kept_mask.append(np.array(mask, dtype=np.uint8))

    offsets = np.zeros(len(kept) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(k) for k in kept])
    tokens = np.concatenate(kept)
    mask = np.concatenate(kept_mask)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{split}_tokens.npy"), tokens)
    np.save(os.path.join(out_dir, f"{split}_offsets.npy"), offsets)
    np.save(os.path.join(out_dir, f"{split}_mask.npy"), mask)

    lengths = np.array(lengths)
    print(f"\n[{split}] {len(ds):,} conversations, kept {len(kept):,} "
          f"({truncated:,} cut to fewer turns), dropped {dropped:,} "
          f"({100 * dropped / len(ds):.1f}%): first answer longer than {max_len}")
    print(f"  full-length median {np.median(lengths):.0f}, p95 {np.percentile(lengths, 95):.0f}, "
          f"max {lengths.max():,}, min {lengths.min()}")
    print(f"  tokens kept {len(tokens):,} ({tokens.nbytes / 1e6:.1f} MB), max id {tokens.max()}")
    print(f"  trained (mask=1) tokens {int(mask.sum()):,} ({100 * mask.mean():.1f}%)")
    print(f"  roles {dict(roles)}")
    print(f"  top sources {sources.most_common(5)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["test", "train"])  # smol-smoltalk has no "validation"
    p.add_argument("--max_len", type=int, default=1025)  # T + 1: x = ids[:-1], y = ids[1:] fit in T=1024
    p.add_argument("--out_dir", default=os.path.join(HERE, "data", "sft"))
    p.add_argument("--limit", type=int, default=None, help="only the first N rows (for testing)")
    args = p.parse_args()

    for split in args.splits:
        prepare_split(split, args.max_len, args.out_dir, args.limit)
