"""Step 9b SFT data: one model that chats, shows its steps, calls the calculator and spells/counts letters.

Mix, in the 01_SFT format (train.npy files read by sft_train.py):
  CoT addition     9,413   "... Show your steps."              -> <think> trace
  tool calling     9,413   "... Use the calculator."           -> <tool> call (the result segment is not trained)
  letter counting  9,413   "How many times ... Show your steps." -> spell-first trace
  spelling        15,120   "Spell trout letter by letter."     (each word once: replay, so spell_sft is not forgotten)
  chats           28,239   as many as the three tasks together, all different
The prompt decides which skill is used. Same train items as the separate branches, so the same held-out sums and words
stay unseen. Start from spell_sft.pt. Splits: train, test (200 of each task + 200 chats), chat_test.

    python prepare_combined.py
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "05_Tools"))
sys.path.append(os.path.join(HERE, "..", "04_CoT"))
from prepare_tools import check, tool_example                                       # noqa: E402
from prepare_cot import chat_examples, check_examples, save, task_examples          # noqa: E402
from tasks import TASKS                                                             # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.join(HERE, "data", "combined"))
    args = p.parse_args()

    train, val = [], []
    for name in ("cot", "tools", "letters_spellfirst"):
        tr, va, _ = TASKS["cot" if name == "tools" else name].splits()              # tools use the CoT pairs
        for items, out in ((tr, train), (va, val)):
            if name == "tools":
                examples = [tool_example(a, b) for a, b in items]
                check(examples, items)
            else:
                examples = task_examples(items, name)
                check_examples(examples, items, name)
            out += examples
        print(f"{name}: {len(tr):,} train, {len(va)} val")
    spell = TASKS["spell"].splits()[0]
    chats = chat_examples("train", len(train), 257, seed=0)
    chat_val = chat_examples("test", 200, 257, seed=1)                              # same 200 chats as every other task
    save(train + task_examples(spell, "spell") + chats, "train", args.out_dir)
    save(val + chat_val, "test", args.out_dir)
    save(chat_val, "chat_test", args.out_dir)
    print(f"checks pass | {len(train):,} task + {len(spell):,} spelling + {len(chats):,} chats | wrote {args.out_dir}")
