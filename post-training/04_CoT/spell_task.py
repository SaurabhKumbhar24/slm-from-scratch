"""7.7b: the spelling exercise. Teaches what is inside a word token, before counting letters.

    user:       Spell trout letter by letter.
    assistant:  letters: t, r, o, u, t

"letters: t, r, ..." uses the same letter tokens as the letter-counting trace ("letters: t 1, r 1, ..."), so the
spelling can carry over. Plan: dpo.pt -> spell SFT -> letters SFT (and letters_direct SFT as the control).

An item is (word, "") so that it fits the (a, b) interface of tasks.py.
Training words: every token that is " word" or " Word" with 4-10 letters, fragments included (" restaur" has letters
too), each used 16 times (= the ~16 uses per word of the 10-epoch letters run). Words related to a val or eval word
of letter_task are left out, so the same 300 words are unseen in both tasks.
"""
import os
import random
import re
import sys
from functools import lru_cache

import letter_task as let

HERE = os.path.dirname(os.path.abspath(__file__))
REPEAT, CHAT_RATIO = 16, 0.25
SPELLED = re.compile(r"letters: ([a-z](?: \d+)?(?:, [a-z](?: \d+)?)*)")


def make_prompt(word, _=""):
    return f"Spell {word} letter by letter."


def make_target(word, _=""):
    return "letters: " + ", ".join(word.lower())


def answer(word, _=""):
    return word.lower()


def spelled(text):
    """The word that a spelling answer or a letter-counting trace writes out ("" if there is none)."""
    m = SPELLED.search(text)
    return "".join(s[0] for s in m.group(1).split(", ")) if m else ""


def spell_reward(text, word):
    return float(spelled(text) == word)


def classify(text, word, _=""):
    """correct | close (at least half of the word's letters in the right place) | wrong | no_format."""
    got, word = spelled(text), word.lower()
    if not got:
        return "no_format"
    if got == word:
        return "correct"
    return "close" if 2 * sum(a == b for a, b in zip(got, word)) >= len(word) else "wrong"


def letter_report(rows):
    """How much of the spelling is right, next to chance (the same spellings compared with other words).
    rows: evaluate_cot rows, grouped by word. Works for the spell and letters tasks."""
    got = [(r["a"].lower(), spelled(r["text"])) for r in rows]
    k = len(got) // 2
    other = [(w, got[(i + k) % len(got)][1]) for i, (w, _) in enumerate(got)]
    out = {}
    for label, ps in (("real", got), ("chance", other)):
        out[label] = {
            "exact": sum(s == w for w, s in ps) / len(ps),
            "first": sum(s[:1] == w[0] for w, s in ps) / len(ps),
            "in_place": sum(a == b for w, s in ps for a, b in zip(w, s)) / sum(len(w) for w, _ in ps),
            "length": sum(len(s) == len(w) for w, s in ps) / len(ps)}
    return out


@lru_cache
def splits(seed=0):
    """(train, val, eval). val and eval are letter_task's words. The first len(eval) training items are lowercase real
    words with the same lengths as the eval words, so `cot_eval.py --seen` is a like-for-like comparison."""
    sys.path.append(os.path.join(HERE, "..", "..", "tokenizer"))
    from bpe import Tokenizer
    tok = Tokenizer.load(os.path.join(HERE, "..", "..", "tokenizer", "fineweb_32k.json"))
    _, val, ev = let.splits()
    held = [w for w, _ in val + ev]
    tokens = (tok.decode([i]) for i in range(32768))
    words = [t[1:] for t in tokens if re.fullmatch(r" [A-Za-z][a-z]{3,9}", t)]
    words = sorted(w for w in words if not any(let.related(w.lower(), h) for h in held))
    random.Random(seed).shuffle(words)

    with open(os.path.join(HERE, "letter_words.txt")) as f:
        real = set(f.read().split())
    by_len = {}
    for w in words:
        if w in real:
            by_len.setdefault(len(w), []).append(w)
    first = [by_len[len(w)].pop() for w, _ in ev]
    chosen = set(first)
    train = first + [w for w in words if w not in chosen]
    return [(w, "") for w in train], [(w, "") for w, _ in val], [(w, "") for w, _ in ev]


@lru_cache
def spelled_only(seed=0):
    """300 letter-counting items (100 each with answer 0 / 1 / 2; these words have no 3+) on words that are in the
    spelling data but in no letter-counting split: does counting work on a word that was only ever spelled?"""
    counted = {w for part in let.splits() for w, _ in part}
    with open(os.path.join(HERE, "letter_words.txt")) as f:
        real = set(f.read().split())
    words = sorted(w for w, _ in splits()[0] if w in real and w not in counted)
    rng = random.Random(seed)
    rng.shuffle(words)
    letters = [c for w in words for c in w]                       # absent letters by frequency, as in letter_task
    items, used = [], set()
    for cls in ("2", "1", "0"):
        pick = [w for w in words if w not in used and (cls == "0" or any(w.count(c) == int(cls) for c in w))][:100]
        assert len(pick) == 100
        used.update(pick)
        for w in pick:
            options = ([c for c in rng.choices(letters, k=200) if c not in w] if cls == "0"
                       else sorted(c for c in set(w) if w.count(c) == int(cls)))
            items.append((w, rng.choice(options)))
    rng.shuffle(items)
    return items


if __name__ == "__main__":
    train, val, ev = splits()
    words = [w for w, _ in train]
    held = {w for w, _ in val + ev}
    assert len(set(words)) == len(words) and len(held) == 500
    assert not any(let.related(w.lower(), h) for w in words for h in held)
    for w, _ in train + val + ev:
        t = make_target(w)
        assert classify(t, w) == "correct" and spell_reward(t, answer(w)) == 1.0 and spelled(t) == w.lower()
    assert spelled(let.make_trace("strawberry", "r")) == "strawberry"
    assert [classify(t, "trout") for t in ("letters: t, r, o, u", "letters: a, b", "trout")] == ["close", "wrong",
                                                                                                 "no_format"]
    assert [len(w) for w in words[:len(ev)]] == [len(w) for w, _ in ev]
    rows = [{"a": w, "text": make_target(w)} for w, _ in ev]
    rep = letter_report(rows)
    assert set(rep["real"].values()) == {1.0} and rep["chance"]["exact"] == 0
    only = spelled_only()
    assert len({w for w, _ in only}) == 300 and {w for w, _ in only} <= set(words)
    assert not {w for w, _ in only} & {w for part in let.splits() for w, _ in part}
    assert [sum(let.count(*i) == n for i in only) for n in (0, 1, 2)] == [100] * 3
    print(make_prompt("trout") + "\n" + make_target("trout"))
    print(f"spell_task checks pass | train {len(train):,} tokens ({sum(w[0].isupper() for w in words):,} capitalized) "
          f"x {REPEAT} | val {len(val)} | eval {len(ev)}")
