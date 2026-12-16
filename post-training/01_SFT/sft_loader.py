import os

import numpy as np
import torch


class SFTLoader:
    def __init__(self, data_dir, split, batch_size, T=1024, device="cpu", seed=0, pad_id=32765):
        self.tokens = np.load(os.path.join(data_dir, f"{split}_tokens.npy"), mmap_mode="r")
        self.mask = np.load(os.path.join(data_dir, f"{split}_mask.npy"), mmap_mode="r")
        self.offsets = np.load(os.path.join(data_dir, f"{split}_offsets.npy"))
        assert len(self.tokens) == len(self.mask) == self.offsets[-1]

        self.n_conv = len(self.offsets) - 1
        self.batch_size = batch_size
        self.T = T
        self.device = torch.device(device)
        self.pad_id = pad_id
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.epoch = 0
        self.order = self.rng.permutation(self.n_conv)
        self.pos = 0

    def _next_indices(self):
        if self.pos + self.batch_size > self.n_conv:
            self.epoch += 1
            self.order = self.rng.permutation(self.n_conv)
            self.pos = 0
        idx = self.order[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return idx

    def get_batch(self):
        B, T = self.batch_size, self.T
        rows = np.full((B, T + 1), self.pad_id, dtype=np.int64)
        keep = np.zeros((B, T + 1), dtype=bool)
        for b, i in enumerate(self._next_indices()):
            start, end = self.offsets[i], self.offsets[i + 1]
            n = min(end - start, T + 1)
            rows[b, :n] = self.tokens[start:start + n]
            keep[b, :n] = self.mask[start:start + n] == 1

        x = torch.from_numpy(rows[:, :-1])
        y = torch.from_numpy(np.where(keep[:, 1:], rows[:, 1:], -100))
        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y

    def get_state(self):
        return {"rng": self.rng.bit_generator.state, "order": self.order.copy(),
                "pos": self.pos, "epoch": self.epoch}

    def set_state(self, state):
        self.rng.bit_generator.state = state["rng"]
        self.order = np.asarray(state["order"])
        self.pos = state["pos"]
        self.epoch = state["epoch"]

    def batches_per_epoch(self):
        return self.n_conv // self.batch_size


if __name__ == "__main__":
    import sys
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tokenizer"))
    from bpe import Tokenizer
    tok = Tokenizer.load(os.path.join(HERE, "..", "..", "tokenizer", "fineweb_32k.json"))

    loader = SFTLoader(os.path.join(HERE, "data", "sft"), "test", batch_size=4)
    x, y = loader.get_batch()
    print("shapes", tuple(x.shape), tuple(y.shape), x.dtype, y.dtype)
    t = y != -100
    print("shift ok:", bool((y[:, :-1][t[:, :-1]] == x[:, 1:][t[:, :-1]]).all()))
    print(f"trained targets: {t.sum().item()} of {t.numel()} ({100 * t.float().mean():.1f}%)")
    print("row 0 trained text:", repr(tok.decode(y[0][t[0]].tolist())[-200:]))
    print("batches per epoch:", loader.batches_per_epoch())

    loader.reset(); a, _ = loader.get_batch()
    loader.reset(); b, _ = loader.get_batch()
    print("reset gives same batch:", torch.equal(a, b))
