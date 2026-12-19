"""7.7: letter counting, the non-math task. The word is one token, so its letters are invisible to the model.

    user:       How many times does the letter r appear in strawberry? Show your steps.
    assistant:  <think>
                letters: s 0, t 0, r 1, a 1, w 1, b 1, e 1, r 2, r 3, y 3      (running count of r)
                </think>
                Answer: 3

An item is (word, letter); it plays the role of (a, b) in the addition task.
Split: 300 eval and 200 val items, all different words, with equally many answers 0 / 1 / 2 / 3+ (so always giving
the same answer scores 25%). Any word sharing a stem with an eval word (first 5 letters, or one is a prefix of the
other) is dropped from val and training; the same for val vs training.
Spelling a held-out word needs knowledge from pretraining: no training example ever spells it.
"""
import os
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

from cot_task import SUFFIX, cot_reward, direct_reward

HERE = os.path.dirname(os.path.abspath(__file__))
N_EVAL, N_VAL, N_TRAIN = 300, 200, 9413                           # 9,413 = as many as the addition task
CLASSES = ("0", "1", "2", "3+")
LINE = re.compile(r"letters: ((?:[a-z] \d+, )*[a-z] \d+)\n")
SPELL_LINE = re.compile(r"letters: ((?:[a-z], )*[a-z])\n")         # spell-first trace, line 1
COUNT_LINE = re.compile(r"count: ((?:[a-z] \d+, )*[a-z] \d+)\n")   # spell-first trace, line 2


def count(word, letter):
    return word.count(letter)


def answer_class(word, letter):
    n = count(word, letter)
    return "3+" if n >= 3 else str(n)


def make_prompt(word, letter):
    return f"How many times does the letter {letter} appear in {word}? Show your steps."


def make_trace(word, letter):
    steps = ", ".join(f"{c} {word[:i + 1].count(letter)}" for i, c in enumerate(word))
    return f"<think>\nletters: {steps}\n</think>\nAnswer: {count(word, letter)}"


def make_spell_first(word, letter):
    """Trace 2: spell in exactly the format of the spelling exercise, then count over the written letters.
        <think>
        letters: t, r, o, u, t
        count: t 1, r 1, o 1, u 1, t 2
        </think>
        Answer: 2
    make_trace writes a number after every letter, which the spelling exercise never does."""
    steps = ", ".join(f"{c} {word[:i + 1].count(letter)}" for i, c in enumerate(word))
    return f"<think>\nletters: {', '.join(word)}\ncount: {steps}\n</think>\nAnswer: {count(word, letter)}"


def make_direct_prompt(word, letter):
    return f"How many times does the letter {letter} appear in {word}?{SUFFIX}"


def make_direct(word, letter):
    return f"Answer: {count(word, letter)}"


def classify(text, word, letter):
    """First error: no_format | spell (letters are not the word) | count (running count wrong) | answer (trace right,
    Answer wrong); correct = all right; lucky = right answer with a wrong trace."""
    ok = cot_reward(text, count(word, letter)) == 1.0
    m = LINE.search(text)
    if "</think>" not in text or not m:
        return "lucky" if ok else "no_format"
    steps = [s.split(" ") for s in m.group(1).split(", ")]
    if "".join(c for c, _ in steps) != word:
        err = "spell"
    elif [int(n) for _, n in steps] != [word[:i + 1].count(letter) for i in range(len(word))]:
        err = "count"
    else:
        err = None
    if ok:
        return "correct" if err is None else "lucky"
    return err or "answer"


def classify_spell_first(text, word, letter):
    """As classify, plus copy: line 1 spells the word but line 2 walks over other letters."""
    ok = cot_reward(text, count(word, letter)) == 1.0
    m1, m2 = SPELL_LINE.search(text), COUNT_LINE.search(text)
    if "</think>" not in text or not m1 or not m2:
        return "lucky" if ok else "no_format"
    steps = [s.split(" ") for s in m2.group(1).split(", ")]
    if m1.group(1).replace(", ", "") != word:
        err = "spell"
    elif "".join(c for c, _ in steps) != word:
        err = "copy"
    elif [int(n) for _, n in steps] != [word[:i + 1].count(letter) for i in range(len(word))]:
        err = "count"
    else:
        err = None
    if ok:
        return "correct" if err is None else "lucky"
    return err or "answer"


def classify_direct(text, word, letter):
    if not re.search(r"Answer: -?\d+", text):
        return "no_format"
    return "correct" if direct_reward(text, count(word, letter)) == 1.0 else "wrong"


def related(w, v):
    return w[:5] == v[:5] or w.startswith(v) or v.startswith(w)


@lru_cache
def splits(seed=0):
    """(train, val, eval) lists of (word, letter)."""
    with open(os.path.join(HERE, "letter_words.txt")) as f:
        words = f.read().split()
    rng = random.Random(seed)
    rng.shuffle(words)
    letters = [c for w in words for c in w]                       # absent letters drawn by letter frequency, so a
                                                                  # rare letter does not give the answer 0 away
    def item(word, cls):
        if cls == "0":
            return word, rng.choice([c for c in rng.choices(letters, k=200) if c not in word])
        options = sorted(c for c in set(word) if answer_class(word, c) == cls)
        return (word, rng.choice(options)) if options else None

    def balanced(pool, n):
        out, used = [], set()
        for cls in reversed(CLASSES):                             # 3+ first: the rarest
            got = 0
            for w in pool:
                if got == n // 4:
                    break
                it = None if w in used else item(w, cls)
                if it:
                    out.append(it)
                    used.add(w)
                    got += 1
            assert got == n // 4, (cls, got)
        rng.shuffle(out)
        return out

    def without(pool, items):
        held = [w for w, _ in items]
        return [w for w in pool if not any(related(w, h) for h in held)]

    ev = balanced(words, N_EVAL)
    pool = without(words, ev)
    val = balanced(pool, N_VAL)
    pool = without(pool, val)

    by_class = defaultdict(set)                                   # training: balanced as far as the words allow
    for cls in CLASSES:
        for _ in range(1 if cls == "3+" else 3):
            by_class[cls] |= {it for it in (item(w, cls) for w in pool) if it}
    rare = sorted(by_class["3+"])
    train, left = rare[:N_TRAIN // 4], N_TRAIN - len(rare[:N_TRAIN // 4])
    for k, cls in enumerate(("2", "1", "0")):
        cand = sorted(by_class[cls])
        rng.shuffle(cand)
        take = min(len(cand), left // (3 - k))
        train += cand[:take]
        left -= take
    rng.shuffle(train)
    return train, val, ev


def letter_only_baseline(train, items):
    """Accuracy of ignoring the word: answer the most common training count of that letter."""
    by = defaultdict(Counter)
    for w, c in train:
        by[c][count(w, c)] += 1
    return sum(by[c].most_common(1)[0][0] == count(w, c) for w, c in items if by[c]) / len(items)


if __name__ == "__main__":
    train, val, ev = splits()
    sets = {"train": train, "val": val, "eval": ev}
    for name, items in sets.items():
        assert len(set(items)) == len(items)
        assert all(classify(make_trace(w, c), w, c) == "correct" for w, c in items)
        assert all(classify_direct(make_direct(w, c), w, c) == "correct" for w, c in items)
        print(f"{name:5s} {len(items):5d} items | {len({w for w, _ in items}):5d} words | answers "
              f"{dict(sorted(Counter(answer_class(w, c) for w, c in items).items()))}")
    tw, vw, ew = ({w for w, _ in s} for s in (train, val, ev))
    assert not any(related(a, b) for a in ew for b in tw | vw) and not any(related(a, b) for a in vw for b in tw)
    t = make_trace("strawberry", "r")
    print(make_prompt("strawberry", "r") + "\n" + t)
    cases = {"correct": t, "spell": t.replace("w 1, ", "").replace("Answer: 3", "Answer: 2"),
             "count": t.replace("y 3", "y 4").replace("Answer: 3", "Answer: 4"), "answer": t.replace("Answer: 3", "Answer: 2"),
             "no_format": "Answer: 3", "lucky": t.replace("w 1, ", "")}
    for want, text in cases.items():
        assert classify(text, "strawberry", "r") == want, (want, classify(text, "strawberry", "r"))
    assert all(classify_spell_first(make_spell_first(w, c), w, c) == "correct" for s in sets.values() for w, c in s)
    t = make_spell_first("strawberry", "r")
    print(t)
    two = t.replace("Answer: 3", "Answer: 2")
    cases = {"correct": t, "answer": two, "spell": two.replace("w, ", ""), "copy": two.replace("w 1, ", ""),
             "count": two.replace("y 3", "y 2"), "no_format": "Answer: 3", "lucky": t.replace("w, ", "")}
    for want, text in cases.items():
        assert classify_spell_first(text, "strawberry", "r") == want, want
    print(f"letter_task checks pass | eval accuracy of a guess from the letter alone: "
          f"{letter_only_baseline(train, ev):.1%}")
