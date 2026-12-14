"""Random training windows from uint16 token shards (written by prepare_fineweb.py).

Shard 0 is validation, all others are training. Shards are memory-mapped, so only the
slices we take are read from disk.
"""
import glob
import os

import numpy as np
import torch


class ShardLoader:
    def __init__(self, data_dir, split, batch_size, context_length, device="cpu", seed=None):
        paths = sorted(glob.glob(os.path.join(data_dir, "fineweb_*.npy")))
        assert len(paths) >= 2, f"need a val shard and at least one train shard in {data_dir}"
        paths = paths[:1] if split == "val" else paths[1:]

        self.shards = [np.load(p, mmap_mode="r") for p in paths]   # nothing read yet
        self.batch_size = batch_size
        self.context_length = context_length
        self.device = torch.device(device)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.n_tokens = sum(len(s) for s in self.shards)

    def get_batch(self):
        B, T = self.batch_size, self.context_length
        buf = np.empty((B, T + 1), dtype=np.int64)
        for b in range(B):
            # pick a shard in proportion to its length (the last one may be shorter)
            s = self.shards[self.rng.choice(len(self.shards), p=self._weights())]
            i = self.rng.integers(0, len(s) - (T + 1) + 1)          # high is exclusive
            buf[b] = s[i:i + T + 1]                                  # uint16 -> int64 copy
        chunk = torch.from_numpy(buf)
        x, y = chunk[:, :-1], chunk[:, 1:]
        if self.device.type == "cuda":
            # pinned memory + non_blocking lets the copy overlap with GPU work
            return (x.pin_memory().to(self.device, non_blocking=True),
                    y.pin_memory().to(self.device, non_blocking=True))
        return x.to(self.device), y.to(self.device)

    def _weights(self):
        if not hasattr(self, "_w"):
            lens = np.array([len(s) for s in self.shards], dtype=np.float64)
            self._w = lens / lens.sum()
        return self._w

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def get_state(self):
        return self.rng.bit_generator.state

    def set_state(self, state):
        self.rng.bit_generator.state = state

if __name__ == "__main__":
    import sys
    import time

    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(HERE, "..", "tokenizer"))
    from bpe import Tokenizer

    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "fineweb")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.load(os.path.join(HERE, "..", "tokenizer", "fineweb_32k.json"))

    train = ShardLoader(data_dir, "train", 8, 1024, device, seed=0)
    val = ShardLoader(data_dir, "val", 8, 1024, device, seed=0)
    print(f"train: {len(train.shards)} shards, {train.n_tokens:,} tokens | "
          f"val: {len(val.shards)} shard, {val.n_tokens:,} tokens")

    x, y = train.get_batch()
    print("shape", tuple(x.shape), tuple(y.shape), x.dtype, x.device)
    print("shift ok:", torch.equal(x[:, 1:], y[:, :-1]), "| max id:", int(x.max()))
    x2, _ = train.get_batch()
    print("different batches:", not torch.equal(x, x2))
    print("sample:", repr(tok.decode(x[0, :80].tolist())))

    t0 = time.time()
    for _ in range(100):
        train.get_batch()
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"get_batch: {(time.time() - t0) * 10:.2f} ms per batch (B=8, T=1024)")
