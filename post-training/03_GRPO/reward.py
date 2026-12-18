"""Task + reward for GRPO: single-step addition with an exactly checkable answer.

From notebooks/01_grpo.ipynb (6.12). sft.pt baseline (50 problems x 8 samples, max 30 new tokens):
  0-99 plain prompt 0.8%, 0-99 + SUFFIX 0.5%, 0-9 + SUFFIX 7.8% (66% of groups all-wrong = no signal).
"""
import random
import re

SUFFIX = " Answer with only the number."


def make_problem(rng, max_n=9):
    """Addition problem with both numbers in [0, max_n]. max_n is the difficulty knob.
    Returns (question text, correct answer)."""
    a = rng.randint(0, max_n)
    b = rng.randint(0, max_n)
    return f"What is {a} + {b}?{SUFFIX}", a + b


def reward(text, answer):
    """1.0 if the last integer in the answer equals the true sum, else 0.0.
    Last, not any: otherwise listing many numbers would be rewarded."""
    numbers = re.findall(r"-?\d+", text)
    if not numbers:
        return 0.0
    return 1.0 if int(numbers[-1]) == answer else 0.0


def eval_problems(n=50, max_n=9, seed=0):
    """Fixed evaluation set: the same n problems every call (same as the notebook's measurement)."""
    rng = random.Random(seed)
    return [make_problem(rng, max_n) for _ in range(n)]


if __name__ == "__main__":
    for text, ans, want in [("37 + 48 = 85", 85, 1.0), ("The answer is 84.", 85, 0.0),
                            ("I don't know", 85, 0.0), ("85 apples, 3 left", 85, 0.0)]:
        assert reward(text, ans) == want, (text, ans)
    assert eval_problems(5) == eval_problems(5)
    print("reward tests pass | first eval problems:", eval_problems(3))
