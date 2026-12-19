"""CoT addition task: prompt, right-to-left scratchpad trace, pass/fail reward, held-out split.

From notebooks/01_cot.ipynb (7.2). The eval pairs are the 2-digit set of 6.17 (03_GRPO
eval_problems(100, 99, 0) = results/grpo_generalization.csv), so plain GRPO and CoT are scored on
the same 99 unique sums. They are never written into any training or validation file.
"""
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "03_GRPO"))
from reward import eval_problems  # noqa: E402


def make_prompt(a, b):
    return f"What is {a} + {b}? Show your steps."


def make_trace(a, b):
    """Right-to-left scratchpad: every line is a single-digit sum + carry (at most 9 + 9 + 1 = 19)."""
    a1, a0 = a // 10, a % 10          # tens, ones (numbers below 10 get tens digit 0)
    b1, b0 = b // 10, b % 10

    s0 = a0 + b0
    w0, c0 = s0 % 10, s0 // 10
    s1 = a1 + b1 + c0                 # tens line always shows "+ carry", even when it is 0
    w1, c1 = s1 % 10, s1 // 10

    lines = ["<think>",
             f"ones: {a0} + {b0} = {s0}, write {w0}, carry {c0}",
             f"tens: {a1} + {b1} + {c0} = {s1}, write {w1}, carry {c1}"]
    if c1:                            # hundreds line only when there is something to carry
        lines.append("hundreds: carry 1, write 1")
    lines += ["</think>", f"Answer: {a + b}"]
    return "\n".join(lines)


def cot_reward(text, answer):
    """1.0 only if the text closes the scratchpad (</think>) and the last integer AFTER it is the answer."""
    if "</think>" not in text:
        return 0.0
    numbers = re.findall(r"-?\d+", text.rsplit("</think>", 1)[1])
    if not numbers:
        return 0.0
    return 1.0 if int(numbers[-1]) == answer else 0.0


def eval_pairs():
    """The 99 unique (a, b) pairs of the 6.17 2-digit test, in a fixed order."""
    pairs = []
    for q, _ in eval_problems(100, 99, 0):
        p = tuple(map(int, re.findall(r"\d+", q)[:2]))
        if p not in pairs:
            pairs.append(p)
    return pairs


def split_pairs(n_val=200, seed=0):
    """All 10,000 pairs of 0..99 minus the eval pairs, shuffled, then n_val split off for validation loss.
    Returns (train, val)."""
    held = set(eval_pairs())
    pairs = [(a, b) for a in range(100) for b in range(100) if (a, b) not in held]
    random.Random(seed).shuffle(pairs)
    return pairs[n_val:], pairs[:n_val]


if __name__ == "__main__":
    assert all(cot_reward(make_trace(a, b), a + b) == 1.0 for a in range(100) for b in range(100))
    assert cot_reward("<think> 146 </think> Answer: 12", 146) == 0.0
    assert cot_reward(make_trace(49, 97).replace("</think>\n", ""), 146) == 0.0
    train, val = split_pairs()
    ev = set(eval_pairs())
    assert len(ev) == 99 and not (set(train) | set(val)) & ev and not set(train) & set(val)
    print(f"cot_task checks pass | train {len(train)} | val {len(val)} | eval {len(ev)}")
