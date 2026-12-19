"""Step 8 SFT data: tool-call examples + replayed short chats, in the 01_SFT format (sft_train.py / SFTLoader).

Tool example (tool_task.make_segments), mask per token:
  [EOT] <|im_start|>user\n{prompt}<|im_end|>\n <|im_start|>assistant\n      0
  <tool>calc(a+b)</tool>                                                     1   model writes the call
  \n<result>{a+b}</result>\n                                                 0   inserted by the tool loop
  Answer: {a+b}<|im_end|>                                                    1   model copies the result
  \n                                                                         0
Each segment is encoded on its own, the same way the tool loop encodes them at generation time.

Chat replay as in 04_CoT/prepare_cot.py (1:1 short smol-smoltalk chats), same splits:
  train, test (mixed val), tool_test, chat_test. The 99 eval pairs are never written.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "04_CoT"))
from prepare_cot import chat_examples, save, sft_prep                                # noqa: E402
from cot_task import with_swaps                                                       # noqa: E402
from tool_task import eval_pairs, make_prompt, make_segments, split_pairs             # noqa: E402

tok, IM_START, IM_END = sft_prep.tok, sft_prep.IM_START, sft_prep.IM_END


def tool_example(a, b):
    ids, mask = sft_prep.format_chat([{"role": "user", "content": make_prompt(a, b)}])
    header = [IM_START] + tok.encode_ordinary("assistant\n")
    ids, mask = ids + header, mask + [0] * len(header)
    for text, trained in make_segments(a, b):
        seg = tok.encode_ordinary(text)
        ids += seg
        mask += [int(trained)] * len(seg)
    ids += [IM_END] + sft_prep.NEWLINE
    mask += [1] + [0] * len(sft_prep.NEWLINE)
    return np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)


def check(examples, pairs):
    """Trained tokens = call + answer + <|im_end|>; untrained assistant part = the result segment."""
    header = tok.encode_ordinary("assistant\n")
    for (ids, m), (a, b) in zip(examples, pairs):
        segs = make_segments(a, b)
        trained = ids[m == 1].tolist()
        assert trained[-1] == IM_END, (a, b)
        assert tok.decode(trained[:-1]) == segs[0][0] + segs[2][0], (a, b)
        k = next(j for j in range(len(ids)) if ids[j] == IM_START and ids[j + 1:j + 1 + len(header)].tolist() == header)
        assistant = ids[k + 1 + len(header):]
        assert tok.decode(assistant[:-2].tolist()) == "".join(t for t, _ in segs), (a, b)
    assert not set(pairs) & with_swaps(eval_pairs())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_val", type=int, default=200)
    p.add_argument("--chat_ratio", type=float, default=1.0)
    p.add_argument("--max_len", type=int, default=257)
    p.add_argument("--out_dir", default=os.path.join(HERE, "data", "tools"))
    args = p.parse_args()

    train_pairs, val_pairs = split_pairs(args.n_val)
    tool_train = [tool_example(a, b) for a, b in train_pairs]
    tool_val = [tool_example(a, b) for a, b in val_pairs]
    check(tool_train, train_pairs)
    check(tool_val, val_pairs)
    chat_train = chat_examples("train", round(args.chat_ratio * len(tool_train)), args.max_len, seed=0)
    chat_val = chat_examples("test", round(args.chat_ratio * len(tool_val)), args.max_len, seed=1)

    save(tool_train + chat_train, "train", args.out_dir)
    save(tool_val + chat_val, "test", args.out_dir)
    save(tool_val, "tool_test", args.out_dir)
    if chat_val:
        save(chat_val, "chat_test", args.out_dir)

    ids, m = tool_train[0]
    out, cur = "", 0
    for x, k in zip(ids.tolist(), m.tolist()):
        if k != cur:
            out += "[[" if k else "]]"
            cur = k
        out += tok.decode([x])
    print("\ntool example, trained part in [[ ]]:\n" + out + ("]]" if cur else ""))
    print(f"\nchecks pass | {len(tool_train):,} tool + {len(chat_train):,} chats | eval pairs held out: "
          f"{len(eval_pairs())} | wrote {args.out_dir}")
