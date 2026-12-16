import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "01_SFT"))
from sft_loader import SFTLoader   # noqa: E402


class PairLoader:
    """Two SFTLoaders over {split}_chosen / {split}_rejected with the SAME seed.
    Same row count + same seed -> same permutation -> row b of both batches is the same pair."""

    def __init__(self, data_dir, split, pairs, T, device, seed):
        self.chosen = SFTLoader(data_dir, f"{split}_chosen", pairs, T, device, seed=seed)
        self.rejected = SFTLoader(data_dir, f"{split}_rejected", pairs, T, device, seed=seed)
        assert self.chosen.n_conv == self.rejected.n_conv
        self.n_pairs = self.chosen.n_conv
        self.pairs = pairs
        self.T = T

    def get_batch(self):
        xc, yc = self.chosen.get_batch()
        xr, yr = self.rejected.get_batch()
        return xc, yc, xr, yr

    def reset(self):
        self.chosen.reset()
        self.rejected.reset()

    @property
    def epoch(self):
        return self.chosen.epoch

    def batches_per_epoch(self):
        return self.chosen.batches_per_epoch()
