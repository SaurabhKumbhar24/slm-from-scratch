"""7.3 data: CoT addition traces + replayed short chats, in the 01_SFT format (sft_train.py / SFTLoader read it).

CoT example = [EOT] <|im_start|>user\n{prompt}<|im_end|>\n <|im_start|>assistant\n{trace}<|im_end|>\n
with loss mask 1 only on the trace + its <|im_end|> (01_SFT format_chat).

Chat replay: CoT data alone made dpo.pt answer EVERY prompt with a <think> addition trace after 160 examples
(smoke test 2026-12-18). So the training set also gets short smol-smoltalk conversations (already tokenized in
01_SFT/data/sft, whole conversations of at most max_len tokens), chat_ratio x as many as CoT examples.

Output in data/cot/ (each split = {split}_{tokens,mask,offsets}.npy):
  train      CoT train pairs + chats from the SFT train split   (SFTLoader shuffles the order)
  test       CoT val pairs + as many chats from the SFT test split  (sft_train.py's val loss, mixed)
  cot_test   CoT val pairs only     (7.4: did it learn the format?)
  chat_test  chats only             (7.4: alignment tax on chat)
The 99 eval pairs (cot_task.eval_pairs) are never written.

    python prepare_cot.py
    python ../01_SFT/sft_train.py --base ../02_DPO/data/models/dpo.pt --data_dir ../04_CoT/data/cot --T 256 ...
"""
import argparse
import importlib.util
import os

import numpy as np

from cot_task import eval_pairs, make_prompt, make_trace, split_pairs

HERE = os.path.dirname(os.path.abspath(__file__))
SFT_DIR = os.path.join(HERE, "..", "01_SFT")

# load 01_SFT/prepare_data.py under another name (same tokenizer + chat template as SFT/DPO/GRPO)
_spec = importlib.util.spec_from_file_location("sft_prep", os.path.join(SFT_DIR, "prepare_data.py"))
sft_prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sft_prep)
format_chat, tok, IM_END = sft_prep.format_chat, sft_prep.tok, sft_prep.IM_END


def cot_examples(pairs):
    out = []
    for a, b in pairs:
        ids, mask = format_chat([{"role": "user", "content": make_prompt(a, b)},
                                 {"role": "assistant", "content": make_trace(a, b)}])
        out.append((np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)))
    return out


def chat_examples(split, n, max_len, seed):
    """n random whole conversations of at most max_len tokens from 01_SFT/data/sft/{split}_*."""
    d = os.path.join(SFT_DIR, "data", "sft")
    tokens = np.load(os.path.join(d, f"{split}_tokens.npy"), mmap_mode="r")
    mask = np.load(os.path.join(d, f"{split}_mask.npy"), mmap_mode="r")
    offsets = np.load(os.path.join(d, f"{split}_offsets.npy"))
    short = np.flatnonzero(np.diff(offsets) <= max_len)
    assert len(short) >= n, f"only {len(short)} {split} chats of <= {max_len} tokens, need {n}"
    pick = np.random.default_rng(seed).choice(short, size=n, replace=False)
    return [(np.array(tokens[offsets[i]:offsets[i + 1]]), np.array(mask[offsets[i]:offsets[i + 1]]))
            for i in np.sort(pick)]


def save(examples, split, out_dir):
    lengths = np.array([len(ids) for ids, _ in examples])
    offsets = np.zeros(len(examples) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    tokens = np.concatenate([ids for ids, _ in examples])
    mask = np.concatenate([m for _, m in examples])
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{split}_tokens.npy"), tokens)
    np.save(os.path.join(out_dir, f"{split}_mask.npy"), mask)
    np.save(os.path.join(out_dir, f"{split}_offsets.npy"), offsets)
    print(f"[{split:9s}] {len(examples):6,} examples | tokens {len(tokens):9,} | length min {lengths.min()} "
          f"median {np.median(lengths):.0f} max {lengths.max()} | trained tokens {int(mask.sum()):,} "
          f"({100 * mask.mean():.1f}%)")


def check_cot(examples, pairs):
    """Round trip: the trained tokens of every CoT example decode to exactly the trace + <|im_end|>."""
    for (ids, m), (a, b) in zip(examples, pairs):
        trained = ids[m == 1].tolist()
        assert trained[-1] == IM_END and m[-1] == 0, (a, b)
        assert tok.decode(trained[:-1]) == make_trace(a, b), (a, b)
    assert not set(pairs) & set(eval_pairs())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_val", type=int, default=200, help="CoT pairs split off for validation")
    p.add_argument("--chat_ratio", type=float, default=1.0, help="chats per CoT example (0 = CoT only)")
    p.add_argument("--max_len", type=int, default=257, help="longest chat kept (T + 1 for T=256)")
    p.add_argument("--out_dir", default=os.path.join(HERE, "data", "cot"))
    args = p.parse_args()

    train_pairs, val_pairs = split_pairs(args.n_val)
    cot_train, cot_val = cot_examples(train_pairs), cot_examples(val_pairs)
    check_cot(cot_train, train_pairs)
    check_cot(cot_val, val_pairs)
    chat_train = chat_examples("train", round(args.chat_ratio * len(cot_train)), args.max_len, seed=0)
    chat_val = chat_examples("test", round(args.chat_ratio * len(cot_val)), args.max_len, seed=1)

    save(cot_train + chat_train, "train", args.out_dir)
    save(cot_val + chat_val, "test", args.out_dir)
    save(cot_val, "cot_test", args.out_dir)
    if chat_val:
        save(chat_val, "chat_test", args.out_dir)

    ids, m = cot_train[0]
    out, cur = "", 0
    for x, k in zip(ids.tolist(), m.tolist()):
        if k != cur:
            out += "[[" if k else "]]"
            cur = k
        out += tok.decode([x])
    print("\nCoT example, trained part in [[ ]]:\n" + out + ("]]" if cur else ""))
    print(f"chat example (first 200 chars): {tok.decode(chat_train[0][0].tolist())[:200]!r}" if chat_train else "")
    print(f"\nchecks pass | {len(cot_train):,} CoT + {len(chat_train):,} chats | eval pairs held out: "
          f"{len(eval_pairs())} | wrote {args.out_dir}")
