import regex
import json
from collections import Counter

GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def get_stats(ids, counts=None, freq=1):
    """Count adjacent pairs in ids, each weighted by freq, adding into counts if given."""
    counter_dict = dict() if counts is None else counts
    for i in range(len(ids) - 1):
        key = (ids[i], ids[i + 1])
        counter_dict[key] = counter_dict.get(key, 0) + freq
    return counter_dict


def merge(ids, pair, idx):
    """Replace every occurrence of pair in ids with idx, left to right, no overlaps."""
    n = len(ids)
    val = []
    i = 0
    while i < n:
        if i != n - 1 and (ids[i], ids[i + 1]) == pair:
            val.append(idx)
            i += 1
        else:
            val.append(ids[i])
        i += 1
    return val


class Tokenizer:

    def __init__(self, pattern=GPT2_PATTERN):
        self.pattern = pattern
        self.compiled = regex.compile(pattern)
        self.merges = {}            # (a, b) -> new id, in training order
        self.special_tokens = {}    # "<|endoftext|>" -> id
        self.cache = {}             # chunk string -> list of ids
        self._build_vocab()

    @property
    def vocab_size(self):
        return len(self.vocab)

    def _build_vocab(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in self.merges.items():
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        for s, idx in self.special_tokens.items():
            self.vocab[idx] = s.encode("utf-8")

    def train(self, text, vocab_size, special_tokens=None, verbose=True):
        """Learn vocab_size - 256 - len(special_tokens) merges, counting each unique chunk once."""
        special_tokens = special_tokens or []
        num_merges = vocab_size - 256 - len(special_tokens)
        assert num_merges >= 0

        word_counts = Counter(self.compiled.findall(text))
        freqs = list(word_counts.values())
        ids = [list(w.encode("utf-8")) for w in word_counts]

        self.merges = {}

        counts = {}
        for chunk, f in zip(ids, freqs):
            get_stats(chunk, counts, freq=f)
            
        for i in range(num_merges):
            pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            best = counts[pair]
            if best <= 0:
                break
            new_id = 256 + i

            for j, w in enumerate(ids):
                if pair[0] not in w:
                    continue
                nw = merge(w, pair, new_id)
                if len(nw) == len(w):
                    continue
                for p in zip(w,w[1:]):
                    counts[p] -= freqs[j]
                for p in zip(nw,nw[1:]):
                    counts[p] = counts.get(p,0) + freqs[j] 
                ids[j] = nw
                
            self.merges[pair] = new_id
            if verbose and i % 100 == 0:
                print(i, pair, best)

        # special tokens get IDs after all the merges
        first = 256 + len(self.merges)
        self.special_tokens = {s: first + k for k, s in enumerate(special_tokens)}
        self.cache = {}
        self._build_vocab()

    def _encode_chunk(self, chunk):
        """Encode one pre-split chunk, applying the earliest-learned merge first."""
        if chunk in self.cache:
            return self.cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self.cache[chunk] = ids
        return ids

    def encode_ordinary(self, text):
        """Encode text, treating special-token strings as plain text (use for user input)."""
        results = []
        for ch in self.compiled.findall(text):
            results.extend(self._encode_chunk(ch))
        return results

    def encode(self, text):
        """Encode text, turning special-token strings into their IDs (use for your own data)."""
        if not self.special_tokens:
            return self.encode_ordinary(text)
        pattern = "(" + "|".join(regex.escape(s) for s in self.special_tokens) + ")"
        ids = []
        for piece in regex.split(pattern, text):
            if piece == "":
                continue
            elif piece in self.special_tokens:
                ids.append(self.special_tokens[piece])
            else:
                ids.extend(self.encode_ordinary(piece))
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[t] for t in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "pattern": self.pattern,
                "merges": [list(p) for p in self.merges],
                "special_tokens": self.special_tokens,
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(data["pattern"])
        tok.merges = {tuple(p): 256 + i for i, p in enumerate(data["merges"])}
        tok.special_tokens = data["special_tokens"]
        tok._build_vocab()
        return tok


if __name__ == "__main__":
    import time
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split="validation")
    text = "\n".join(ds["text"])

    tok = Tokenizer()
    t0 = time.time()
    tok.train(text, vocab_size=1025, special_tokens=["<|endoftext|>"])
    print(f"trained {len(tok.merges)} merges in {time.time() - t0:.0f}s, vocab size {tok.vocab_size}")
    tok.save("tinystories_1024.json")
