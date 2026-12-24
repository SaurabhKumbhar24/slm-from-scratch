"""Every task the CoT pipeline can run. prepare_cot.py, cot_eval.py and cot_grpo.py take --task <name>.

An item is a pair: (a, b) for addition, (word, letter) for letter counting. The *_direct / direct tasks are the
no-trace controls: same items and the same final "Answer: N" line, without the steps.
"""
from dataclasses import dataclass
from typing import Callable

import cot_task as add
import letter_task as let
import spell_task as spl


@dataclass(frozen=True)
class Task:
    prompt: Callable        # item -> question
    target: Callable        # item -> assistant text
    answer: Callable        # item -> correct integer
    reward: Callable        # (text, answer) -> 0/1
    classify: Callable      # (text, *item) -> kind of answer ("correct" = fully right)
    fmt: str                # text that shows the format was used (GRPO log column `format`)
    leak: str               # an answer to a chat prompt starting with this = the format leaked into chat
    splits: Callable        # () -> (train, val, eval) items
    groups: dict            # name -> (item -> bool): success is also reported per group
    what: str               # name of the held-out set in printouts
    report: Callable = None  # rows -> {"real": .., "chance": ..}: letter-level spelling accuracy (cot_eval.py)
    repeat: int = 1         # copies of every training item per epoch (prepare_cot.py)
    chat_ratio: float = 1.0  # replayed chats per training example (prepare_cot.py)
    max_new: int = 80       # longest answer sampled (cot_eval.py, cot_grpo.py)


def _add_splits():
    return (*add.split_pairs(), add.eval_pairs())


def _plus(a, b):
    return a + b


_carry = {"carry": lambda a, b: a % 10 + b % 10 >= 10, "no_carry": lambda a, b: a % 10 + b % 10 < 10}
_counts = {f"n={c}": (lambda w, l, c=c: let.answer_class(w, l) == c) for c in let.CLASSES}
_lengths = {"4-6 letters": lambda w, _: len(w) <= 6, "7-10 letters": lambda w, _: len(w) > 6}

TASKS = {
    "cot": Task(add.make_prompt, add.make_trace, _plus, add.cot_reward, add.classify, "</think>", "<think>",
                _add_splits, _carry, "2-digit"),
    "direct": Task(add.make_direct_prompt, add.make_direct, _plus, add.direct_reward, add.classify_direct, "Answer:",
                   "Answer:", _add_splits, _carry, "2-digit"),
    "filler": Task(add.make_prompt, add.make_filler, _plus, add.cot_reward, add.classify_filler, "</think>", "<think>",
                   _add_splits, _carry, "2-digit"),
    "letters": Task(let.make_prompt, let.make_trace, let.count, add.cot_reward, let.classify, "</think>", "<think>",
                    let.splits, _counts, "words", report=spl.letter_report),
    "letters_spellfirst": Task(let.make_prompt, let.make_spell_first, let.count, add.cot_reward,
                               let.classify_spell_first, "</think>", "<think>", let.splits, _counts, "words",
                               report=spl.letter_report, max_new=110),
    "letters_direct": Task(let.make_direct_prompt, let.make_direct, let.count, add.direct_reward, let.classify_direct,
                           "Answer:", "Answer:", let.splits, _counts, "words"),
    "spell": Task(spl.make_prompt, spl.make_target, spl.answer, spl.spell_reward, spl.classify, "letters:", "letters:",
                  spl.splits, _lengths, "words", report=spl.letter_report, repeat=spl.REPEAT,
                  chat_ratio=spl.CHAT_RATIO),
}
