import argparse
import importlib.util
import os

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))

_spec = importlib.util.spec_from_file_location(
    "sft_prep", os.path.join(HERE, "..", "01_SFT", "prepare_data.py"))
sft_prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sft_prep)
format_chat = sft_prep.format_chat


def format_pair_side(messages):
    ids, mask = format_chat(messages)
    header = [sft_prep.IM_START] + sft_prep.tok.encode_ordinary("assistant\n")
    prompt_len = len(format_chat(messages[:-1])[0]) + len(header)
    mask = [0] * prompt_len + mask[prompt_len:]
    return ids, mask, prompt_len


def prepare_split(split, max_len, out_dir, min_margin, limit=None):
    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    name = split.replace("_prefs", "")          # train_prefs -> train

    sides = {"chosen": ([], []), "rejected": ([], [])}
    drops = {"tie/margin": 0, "bad format": 0, "same answer": 0, "too long": 0}
    len_c, len_r, ans_c, ans_r, margins = [], [], [], [], []

    for row in tqdm(ds, desc=split):
        c_msgs, r_msgs = row["chosen"], row["rejected"]
        margin = row["score_chosen"] - row["score_rejected"]
        if margin <= min_margin:
            drops["tie/margin"] += 1
            continue
        if (c_msgs[-1]["role"] != "assistant" or r_msgs[-1]["role"] != "assistant"
                or c_msgs[:-1] != r_msgs[:-1]):    
            drops["bad format"] += 1
            continue
        if c_msgs[-1]["content"].strip() == r_msgs[-1]["content"].strip():
            drops["same answer"] += 1
            continue

        c_ids, c_mask, c_plen = format_pair_side(c_msgs)
        r_ids, r_mask, r_plen = format_pair_side(r_msgs)
        len_c.append(len(c_ids))
        len_r.append(len(r_ids))
        if len(c_ids) > max_len or len(r_ids) > max_len:   
            drops["too long"] += 1
            continue
        assert c_plen == r_plen and c_ids[:c_plen] == r_ids[:r_plen]   

        for side, ids, mask in (("chosen", c_ids, c_mask), ("rejected", r_ids, r_mask)):
            sides[side][0].append(np.array(ids, dtype=np.uint16))
            sides[side][1].append(np.array(mask, dtype=np.uint8))
        ans_c.append(sum(c_mask))
        ans_r.append(sum(r_mask))
        margins.append(margin)

    os.makedirs(out_dir, exist_ok=True)
    for side, (ids_list, mask_list) in sides.items():
        offsets = np.zeros(len(ids_list) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(a) for a in ids_list])
        np.save(os.path.join(out_dir, f"{name}_{side}_tokens.npy"), np.concatenate(ids_list))
        np.save(os.path.join(out_dir, f"{name}_{side}_mask.npy"), np.concatenate(mask_list))
        np.save(os.path.join(out_dir, f"{name}_{side}_offsets.npy"), offsets)

    kept = len(ans_c)
    ans_c, ans_r = np.array(ans_c), np.array(ans_r)
    print(f"\n[{split}] {len(ds):,} pairs -> kept {kept:,} ({100 * kept / len(ds):.1f}%)")
    print(f"  dropped: {drops}")
    print(f"  full length (before the length filter): chosen median {np.median(len_c):.0f}, "
          f"rejected median {np.median(len_r):.0f}")
    print(f"  kept answer tokens (mask=1): chosen mean {ans_c.mean():.0f}, rejected mean {ans_r.mean():.0f}; "
          f"chosen longer in {100 * (ans_c > ans_r).mean():.1f}% of pairs")
    print(f"  score margin: median {np.median(margins):.1f}, mean {np.mean(margins):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["test_prefs", "train_prefs"])
    p.add_argument("--max_len", type=int, default=1025)     
    p.add_argument("--min_margin", type=float, default=0.0)  
    p.add_argument("--out_dir", default=os.path.join(HERE, "data", "dpo"))
    p.add_argument("--limit", type=int, default=None, help="only the first N rows (for testing)")
    args = p.parse_args()

    for split in args.splits:
        prepare_split(split, args.max_len, args.out_dir, args.min_margin, args.limit)
