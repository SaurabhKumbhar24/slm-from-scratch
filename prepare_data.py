from datasets import load_dataset
import os
from tqdm import tqdm
import numpy as np
from train import enc

EOT = enc.eot_token
OUT_DIR = "data/"
CHUNK = 10_000

def tokenize_split(ds):
    chunks = []
    for start in tqdm(range(0, len(ds), CHUNK)):
        texts = ds[start: start+CHUNK]["text"]
        ids_list = enc.encode_ordinary_batch(texts)
        buf = []
        for id in ids_list:
            buf.append(EOT)
            buf.extend(id)
        assert max(buf) < 2**16
        chunks.append(np.array(buf, dtype=np.uint16))
    return np.concatenate(chunks)

if __name__ == "__main__":

    os.makedirs(OUT_DIR, exist_ok=True)

    train_ds = load_dataset("roneneldan/TinyStories", split="train")
    val_ds = load_dataset("roneneldan/TinyStories", split="validation")

    for split in ["train","validation"]:
        if split == "train":
            ds = train_ds
        else:
            ds = val_ds
        arr = tokenize_split(ds)
        path = os.path.join(OUT_DIR, f"tinystories_{split}.npy")
        np.save(path, arr)
        print(f"{split}: {len(ds):,} stories, {len(arr):,} tokens, dtype {arr.dtype} -> {path}")


