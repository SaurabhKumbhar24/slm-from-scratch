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
The 99 eval pairs (cot_task.eval_pairs) are never written, in either order.

--task direct builds the control in data/direct/: same pairs and same replayed chats, plain-GRPO prompt, answer
"Answer: 146" with no trace (splits train, test, direct_test, chat_test).
--task letters / letters_direct do the same for letter counting (letter_task.py); letters_spellfirst has the same
questions as letters, but its trace spells the word first and counts in a second line.
--task spell: the spelling exercise (spell_task.py): every word 16 times per epoch + 0.25 chats per example. All those
chats are different ones, so this does not overfit a small chat set the way 10 epochs over one dataset did.
--replay spell adds every training item of the spell task once to train, so a letters SFT that starts from spell_sft.pt
does not forget the spellings (without it: 99.9% -> 16%). Only train changes; output goes to data/<task>_replay_spell.

    python prepare_cot.py
    python ../01_SFT/sft_train.py --base ../02_DPO/data/models/dpo.pt --data_dir ../04_CoT/data/cot --T 256 ...
"""
import argparse
import importlib.util
import os

import numpy as np

from cot_task import with_swaps
from tasks import TASKS

HERE = os.path.dirname(os.path.abspath(__file__))
SFT_DIR = os.path.join(HERE, "..", "01_SFT")

# load 01_SFT/prepare_data.py under another name (same tokenizer + chat template as SFT/DPO/GRPO)
_spec = importlib.util.spec_from_file_location("sft_prep", os.path.join(SFT_DIR, "prepare_data.py"))
sft_prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sft_prep)
format_chat, tok, IM_END = sft_prep.format_chat, sft_prep.tok, sft_prep.IM_END


def task_examples(pairs, task):
    prompt, target = TASKS[task].prompt, TASKS[task].target
    out = []
    for a, b in pairs:
        ids, mask = format_chat([{"role": "user", "content": prompt(a, b)},
                                 {"role": "assistant", "content": target(a, b)}])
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


def check_examples(examples, pairs, task):
    """Round trip: the trained tokens of every example decode to exactly the target + <|im_end|>."""
    for (ids, m), (a, b) in zip(examples, pairs):
        trained = ids[m == 1].tolist()
        assert trained[-1] == IM_END and m[-1] == 0, (a, b)
        assert tok.decode(trained[:-1]) == TASKS[task].target(a, b), (a, b)
    assert not set(pairs) & with_swaps(TASKS[task].splits()[2])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), default="cot")
    p.add_argument("--chat_ratio", type=float, default=None, help="chats per task example (0 = none; default: tasks.py)")
    p.add_argument("--repeat", type=int, default=None, help="copies of each training item (default: tasks.py)")
    p.add_argument("--replay", choices=list(TASKS), default=None, help="also add this task's training items, once each")
    p.add_argument("--max_len", type=int, default=257, help="longest chat kept (T + 1 for T=256)")
    p.add_argument("--out_dir", default=None, help="default: data/<task>")
    args = p.parse_args()
    args.out_dir = args.out_dir or os.path.join(HERE, "data", args.task + (f"_replay_{args.replay}" if args.replay else ""))
    chat_ratio = TASKS[args.task].chat_ratio if args.chat_ratio is None else args.chat_ratio
    repeat = args.repeat or TASKS[args.task].repeat

    train_pairs, val_pairs, held_out = TASKS[args.task].splits()
    cot_train, cot_val = task_examples(train_pairs, args.task), task_examples(val_pairs, args.task)
    check_examples(cot_train, train_pairs, args.task)
    check_examples(cot_val, val_pairs, args.task)
    cot_train = cot_train * repeat
    chat_train = chat_examples("train", round(chat_ratio * len(cot_train)), args.max_len, seed=0)
    chat_val = chat_examples("test", len(cot_val) if chat_ratio else 0, args.max_len, seed=1)   # same 200 in all tasks

    replay = []
    if args.replay:
        assert args.replay != args.task
        items = TASKS[args.replay].splits()[0]
        words = {str(a).lower() for a, _ in items}
        assert not words & {str(a) for a, _ in val_pairs + held_out}, "replay contains a val or eval word"
        replay = task_examples(items, args.replay)
        check_examples(replay, items, args.replay)

    save(cot_train + replay + chat_train, "train", args.out_dir)
    save(cot_val + chat_val, "test", args.out_dir)
    save(cot_val, f"{args.task}_test", args.out_dir)
    if chat_val:
        save(chat_val, "chat_test", args.out_dir)

    ids, m = cot_train[0]
    out, cur = "", 0
    for x, k in zip(ids.tolist(), m.tolist()):
        if k != cur:
            out += "[[" if k else "]]"
            cur = k
        out += tok.decode([x])
    print(f"\n{args.task} example, trained part in [[ ]]:\n" + out + ("]]" if cur else ""))
    print(f"chat example (first 200 chars): {tok.decode(chat_train[0][0].tolist())[:200]!r}" if chat_train else "")
    print(f"\nchecks pass | {len(cot_train):,} {args.task} + {len(replay):,} replayed {args.replay or 'items'} + {len(chat_train):,} chats | eval items held out: "
          f"{len(held_out)} | wrote {args.out_dir}")
