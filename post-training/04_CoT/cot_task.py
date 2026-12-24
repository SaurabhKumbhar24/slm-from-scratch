"""CoT addition task: prompt, right-to-left scratchpad trace, pass/fail reward, held-out split.

From notebooks/01_cot.ipynb (7.2). The eval pairs are the 2-digit set of 6.17 (03_GRPO
eval_problems(100, 99, 0) = results/grpo_generalization.csv), so plain GRPO and CoT are scored on
the same 99 unique sums. Neither a + b nor the swapped b + a of an eval pair is ever written into a training or
validation file (before 2026-12-19 only a + b was excluded, and 93 of 99 swapped sums were in training).

Also the direct-answer control: same pairs, same final line, no trace. CoT vs direct isolates the steps.
"""
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "03_GRPO"))
from reward import SUFFIX, eval_problems, reward as direct_reward  # noqa: E402,F401  (last integer == answer)

ONES = re.compile(r"ones: (\d+) \+ (\d+) = (\d+), write (\d+), carry (\d+)")
TENS = re.compile(r"tens: (\d+) \+ (\d+) \+ (\d+) = (\d+), write (\d+), carry (\d+)")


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


def make_direct_prompt(a, b):
    """The plain-GRPO prompt (03_GRPO/reward.py)."""
    return f"What is {a} + {b}?{SUFFIX}"


def make_direct(a, b):
    """The last line of make_trace, alone."""
    return f"Answer: {a + b}"


def classify(text, a, b):
    """First error in the trace (listed in cot_eval.py), 'correct' or 'lucky'."""
    ok = cot_reward(text, a + b) == 1.0
    o, t = ONES.search(text), TENS.search(text)
    if "</think>" not in text or not o or not t:
        return "lucky" if ok else "no_format"
    x0, y0, s0, w0, c0 = map(int, o.groups())
    x1, y1, cin, s1, w1, c1 = map(int, t.groups())
    if (x0, y0, x1, y1) != (a % 10, b % 10, a // 10, b // 10):
        err = "copy"
    elif cin != c0:
        err = "carry_in"
    elif s0 != x0 + y0 or (w0, c0) != (s0 % 10, s0 // 10) or s1 != x1 + y1 + cin or (w1, c1) != (s1 % 10, s1 // 10):
        err = "digit_sum"
    elif ("hundreds:" in text) != (c1 == 1):
        err = "hundreds"
    else:
        err = None                                              # trace right, so it says a + b
    if ok:
        return "correct" if err is None else "lucky"
    return err or "answer"                                      # right trace, wrong Answer line


FILLER_TOKENS = 40          # the longest trace body (with a hundreds line) is 40 tokens, the shorter one 30
FILLER = " ".join(["."] * FILLER_TOKENS)        # "." then " ." x 39: one token each


def make_filler(a, b):
    """Filler-token control (Pfau et al., 2024): the CoT prompt and the CoT layout, but the steps are replaced by a
    fixed run of dots. The model gets at least as many tokens to compute in as with the real trace, and the length
    says nothing about the sum. If filler does as well as the trace, the trace's content does not matter."""
    return f"<think>\n{FILLER}\n</think>\nAnswer: {a + b}"


def classify_filler(text, a, b):
    """no_format (no </think>), not_filler (something other than the dots inside <think>), answer (wrong), correct."""
    if "</think>" not in text:
        return "no_format"
    inner = text.split("</think>", 1)[0].split("<think>", 1)[-1]
    if set(inner.split()) - {"."}:
        return "not_filler"
    return "correct" if cot_reward(text, a + b) == 1.0 else "answer"


def classify_direct(text, a, b):
    if not re.search(r"Answer: -?\d+", text):
        return "no_format"
    return "correct" if direct_reward(text, a + b) == 1.0 else "wrong"


def eval_pairs():
    """The 99 unique (a, b) pairs of the 6.17 2-digit test, in a fixed order."""
    pairs = []
    for q, _ in eval_problems(100, 99, 0):
        p = tuple(map(int, re.findall(r"\d+", q)[:2]))
        if p not in pairs:
            pairs.append(p)
    return pairs


def with_swaps(pairs):
    """The pairs plus their swapped versions, as a set."""
    return {q for a, b in pairs for q in ((a, b), (b, a))}


def split_pairs(n_val=200, seed=0):
    """All 10,000 pairs of 0..99 minus the eval pairs in BOTH orders, shuffled; n_val go to validation and their
    swapped versions are dropped from training too. Returns (train, val)."""
    held = with_swaps(eval_pairs())
    pairs = [(a, b) for a in range(100) for b in range(100) if (a, b) not in held]
    random.Random(seed).shuffle(pairs)
    val = pairs[:n_val]
    val_both = with_swaps(val)
    return [p for p in pairs[n_val:] if p not in val_both], val


if __name__ == "__main__":
    assert all(cot_reward(make_trace(a, b), a + b) == 1.0 for a in range(100) for b in range(100))
    assert cot_reward("<think> 146 </think> Answer: 12", 146) == 0.0
    assert cot_reward(make_trace(49, 97).replace("</think>\n", ""), 146) == 0.0
    train, val = split_pairs()
    ev = set(eval_pairs())
    assert len(ev) == 99 and not (set(train) | set(val)) & with_swaps(ev) and not set(train) & with_swaps(val)
    assert len(set(train)) == len(train) and len(set(val)) == len(val) == 200
    assert {n for p in train for n in p} == set(range(100))      # every number still appears in training
    assert all(direct_reward(make_direct(a, b), a + b) == 1.0 for a, b in train)
    assert all(classify_filler(make_filler(a, b), a, b) == "correct" for a, b in train)
    assert classify_filler(make_filler(49, 97).replace("146", "145"), 49, 97) == "answer"
    assert classify_filler(make_trace(49, 97), 49, 97) == "not_filler"
    assert classify_filler("Answer: 146", 49, 97) == "no_format"
    print(f"cot_task checks pass | train {len(train)} | val {len(val)} | eval {len(ev)}")
