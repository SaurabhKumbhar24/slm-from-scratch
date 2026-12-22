"""HellaSwag: does the model find the right ending of a short scene the most likely of four?

10,042 validation questions (random guessing: 25%). Nothing is generated: for each ending we add up the
log-probabilities of its tokens after the context, and pick the highest.

  acc       ending with the highest total log-probability (favours short endings)
  acc_norm  total divided by the ending's length in characters: the usual headline number. Characters, not tokens,
            so models with different tokenizers are compared on the same text.

The text is prepared as in lm-evaluation-harness, so the scores are comparable to published ones:
  context = clean(activity_label + ": " + ctx_a + " " + ctx_b.capitalize()),  ending = " " + clean(ending)
Every sequence starts with the model's end-of-text token, the document separator in pretraining.

The same code scores this project's checkpoints and Hugging Face models (the baselines):
  python hellaswag.py --model ../pretraining/data/models_cloud/main.pt --name m125_base
  python hellaswag.py --model gpt2 --name gpt2_124m
  python hellaswag.py --model HuggingFaceTB/SmolLM2-135M --name smollm2_135m
  python hellaswag.py --model gpt2 --name test --limit 100        # quick check on the first 100 questions

Writes results/hellaswag_<name>.json (scores) and results/hellaswag_<name>_scores.npz (every ending's log-prob, for
paired comparisons between models).
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ------------------------------------------------------------------ data

def load_hellaswag():
    path = hf_hub_download("Rowan/hellaswag", "default/validation/0000.parquet", repo_type="dataset",
                           revision="refs/convert/parquet", local_dir=os.path.join(HERE, "data", "hellaswag"))
    return pd.read_parquet(path)


def clean(text):
    """lm-evaluation-harness's HellaSwag preprocessing (WikiHow items contain "[title]" and "[header]" markers)."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def question(row):
    context = clean(row.activity_label + ": " + row.ctx_a + " " + row.ctx_b.capitalize())
    return context, [" " + clean(e) for e in row.endings], int(row.label)


# ------------------------------------------------------------------ models: same interface for ours and HF

class OurModel:
    """A checkpoint of this project: {"model": state dict, "config": GPT arguments}."""

    def __init__(self, path, device):
        sys.path.append(os.path.join(ROOT, "pretraining"))
        sys.path.append(os.path.join(ROOT, "tokenizer"))
        from bpe import Tokenizer
        from model import GPT
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model = GPT(**ckpt["config"])
        self.model.load_state_dict(ckpt["model"])
        self.model.to(device).eval()
        self.tok = Tokenizer.load(os.path.join(ROOT, "tokenizer", "fineweb_32k.json"))
        self.start = self.tok.special_tokens["<|endoftext|>"]
        self.max_len = ckpt["config"]["context_length"]
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def encode(self, text):
        return self.tok.encode_ordinary(text)

    def logits(self, x):
        return self.model(x)[0]


class HFModel:
    """A Hugging Face causal LM, e.g. gpt2 or HuggingFaceTB/SmolLM2-135M."""

    def __init__(self, name, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
        self.start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.max_len = getattr(self.model.config, "max_position_embeddings", 1024)
        self.n_params = self.model.num_parameters()

    def encode(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def logits(self, x):
        return self.model(x).logits


# ------------------------------------------------------------------ scoring

@torch.no_grad()
def score_batch(lm, items, device):
    """items: list of (context, endings). Returns (n, 4) sums of the endings' token log-probs and (n, 4) token counts."""
    seqs, spans = [], []
    for context, endings in items:
        ctx = [lm.start] + lm.encode(context)
        for ending in endings:
            end = lm.encode(ending)
            ids = (ctx + end)[-lm.max_len:]                       # left-truncate if ever too long (never for HellaSwag)
            seqs.append(ids)
            spans.append((len(ids) - len(end), len(end)))         # where the ending starts, its length
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)                           # right padding: never used as a target
    x = x.to(device)
    logits = lm.logits(x)[:, :-1].float()                         # position t predicts token t + 1
    logp = -F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")   # (rows, T - 1) token log-probs
    sums = torch.stack([logp[i, s - 1:s - 1 + n].sum() for i, (s, n) in enumerate(spans)])
    counts = torch.tensor([n for _, n in spans])
    return sums.view(-1, 4).cpu().numpy(), counts.view(-1, 4).numpy()


def stderr(p, n):
    return math.sqrt(p * (1 - p) / n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="a .pt checkpoint of this project, or a Hugging Face model name")
    p.add_argument("--name", required=True, help="results file name")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions (quick check)")
    p.add_argument("--batch", type=int, default=2, help="questions per forward pass (4 sequences each); 2 fits a 4 GB GPU")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = OurModel(args.model, device) if args.model.endswith(".pt") else HFModel(args.model, device)
    data = load_hellaswag()
    if args.limit:
        data = data.iloc[:args.limit]
    items = [question(r) for r in data.itertuples()]
    labels = np.array([label for _, _, label in items])
    chars = np.array([[len(e) for e in endings] for _, endings, _ in items])
    print(f"{args.name}: {lm.n_params:,} params | {len(items):,} questions | {device}")

    t0, sums, counts = time.time(), [], []
    for i in tqdm(range(0, len(items), args.batch), desc=args.name):
        s, c = score_batch(lm, [(ctx, ends) for ctx, ends, _ in items[i:i + args.batch]], device)
        sums.append(s)
        counts.append(c)
    sums, counts = np.concatenate(sums), np.concatenate(counts)

    acc = (sums.argmax(1) == labels).mean()
    acc_norm = ((sums / chars).argmax(1) == labels).mean()
    split = data.split_type.to_numpy()
    result = {"name": args.name, "model": args.model, "params": lm.n_params, "n": len(items),
              "acc": acc, "acc_stderr": stderr(acc, len(items)),
              "acc_norm": acc_norm, "acc_norm_stderr": stderr(acc_norm, len(items)),
              "acc_norm_by_split": {k: float(((sums / chars).argmax(1) == labels)[split == k].mean())
                                    for k in np.unique(split)},
              "sec": round(time.time() - t0),
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None}
    result = {k: float(v) if isinstance(v, np.floating) else v for k, v in result.items()}

    out = os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"hellaswag_{args.name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    np.savez(os.path.join(out, f"hellaswag_{args.name}_scores.npz"), logprob=sums, tokens=counts, chars=chars,
             label=labels, ind=data.ind.to_numpy())
    print(f"{args.name}: acc {acc:.2%} ± {result['acc_stderr']:.2%} | acc_norm {acc_norm:.2%} ± "
          f"{result['acc_norm_stderr']:.2%} | {result['sec']} s | results/hellaswag_{args.name}.json")


if __name__ == "__main__":
    main()
