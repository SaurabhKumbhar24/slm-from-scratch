"""7.7: build letter_words.txt, the word list of the letter-counting task. Run once; the list is committed.

A word is kept if " word" is ONE token of fineweb_32k.json, 4-10 lowercase letters, and it is a real word rather than
a fragment (" restaur" + "ant"): in pretraining shard 0 the token appears >= 200 times as a whole word, and in >= 90%
of its uses the next token does not continue it.
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tokenizer"))
from bpe import Tokenizer  # noqa: E402

if __name__ == "__main__":
    tok = Tokenizer.load(os.path.join(ROOT, "tokenizer", "fineweb_32k.json"))
    V = 32768
    text = [tok.decode([i]) for i in range(V)]
    continues = np.array([bool(re.match(r"[A-Za-z\ufffd]", s)) for s in text])
    shard = np.load(os.path.join(ROOT, "pretraining", "data", "fineweb", "fineweb_0000.npy"))
    total = np.bincount(shard[:-1], minlength=V)
    whole = total - np.bincount(shard[:-1][continues[shard[1:]]], minlength=V)
    words = sorted(text[i][1:] for i in range(V) if re.fullmatch(r" [a-z]{4,10}", text[i])
                   and whole[i] >= 200 and whole[i] >= 0.9 * total[i])
    with open(os.path.join(HERE, "letter_words.txt"), "w", newline="\n") as f:
        f.write("\n".join(words) + "\n")
    print(len(words), "words")
