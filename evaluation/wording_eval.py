"""New-wording test: does a trained addition skill survive when the question is asked in other words?

The same 99 held-out 2-digit sums as the paper (04_CoT/cot_task.eval_pairs), sampled as in cot_eval.py /
tool_eval.py (temperature 0.7, top-k 50, G answers per sum). Each method keeps its own instruction and only
the question changes:

    trained  What is 23 + 58?            + cue
    add      Add 23 and 58.              + cue
    sum_of   What is the sum of 23 and 58? + cue
    compact  23+58=?                     + cue

    cues: cot " Show your steps." | tool " Use the calculator." | direct " Answer with only the number."

Per method and wording it reports success (the method's own reward: cot_reward / tool_reward / last integer)
and format use (</think> written / a valid calc call / "Answer:" written), so a lost format and a wrong sum
inside a kept format can be told apart.

    python wording_eval.py --checkpoint path/to/m250_cot_grpo_s1.pt --methods cot
    python wording_eval.py --checkpoint path/to/m250_combined_grpo_s1.pt --methods cot tool
Writes results/wording_<name>.json (summary + 3 example answers per cell).
"""
import argparse
import json
import os
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for sub in ("03_GRPO", "04_CoT", "05_Tools"):
    sys.path.append(os.path.join(ROOT, "post-training", sub))
import grpo_train as gt                                           # noqa: E402
from cot_eval import sample_many                                  # noqa: E402
from cot_task import classify as cot_classify, cot_reward, eval_pairs  # noqa: E402
from reward import SUFFIX, reward as direct_reward                # noqa: E402
from tool_eval import sample_with_tools                           # noqa: E402
from tool_task import CALL_RE, classify as tool_classify, tool_reward  # noqa: E402

WORDINGS = {
    "trained": "What is {a} + {b}?",
    "add": "Add {a} and {b}.",
    "sum_of": "What is the sum of {a} and {b}?",
    "compact": "{a}+{b}=?",
}
CUES = {"cot": " Show your steps.", "tool": " Use the calculator.", "direct": SUFFIX}
MAX_NEW = {"cot": 80, "tool": 40, "direct": 40}


def score(method, text, a, b):
    """(reward, format used, kind)"""
    if method == "cot":
        return cot_reward(text, a + b), "</think>" in text, cot_classify(text, a, b)
    if method == "tool":
        return tool_reward(text, a + b), bool(CALL_RE.search(text)), tool_classify(text, a, b)
    r = direct_reward(text, a + b)
    return float(r), "Answer:" in text, "correct" if r else "wrong"


def sample(model, method, prompts, G, temperature, top_k, g, max_rows):
    """Texts per prompt. Prompts are grouped by token length (both samplers batch equal-length prompts only)."""
    order = {}
    for i, p in enumerate(prompts):
        order.setdefault(len(p), []).append(i)
    texts = [None] * len(prompts)
    for _, idx in sorted(order.items()):
        group = [prompts[i] for i in idx]
        if method == "tool":
            out = sample_with_tools(model, group, G, MAX_NEW[method], temperature, top_k, g, max_rows)
            res = [t for t, _, _ in out]
        else:
            out = sample_many(model, group, G, MAX_NEW[method], temperature, top_k, g, max_rows)
            res = [t for t, _ in out]
        for i, t in zip(idx, res):
            texts[i] = t
    return texts


def run(model, method, wording, pairs, G, temperature, top_k, seed, max_rows):
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    questions = [WORDINGS[wording].format(a=a, b=b) + CUES[method] for a, b in pairs]
    prompts = [gt.build_prompt(q) for q in questions]
    texts = sample(model, method, prompts, G, temperature, top_k, g, max_rows)
    n = ok = fmt = 0
    kinds, examples = {}, []
    for q, (a, b), ts in zip(questions, pairs, texts):
        for t in ts:
            r, f, k = score(method, t, a, b)
            n += 1
            ok += r
            fmt += f
            kinds[k] = kinds.get(k, 0) + 1
        if len(examples) < 3:
            examples.append({"question": q, "answer": a + b, "text": ts[0]})
    return {"success": ok / n, "format": fmt / n, "n_answers": n,
            "kinds": {k: v / n for k, v in sorted(kinds.items())}, "examples": examples}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--methods", nargs="+", choices=list(CUES), required=True)
    p.add_argument("--wordings", nargs="+", choices=list(WORDINGS), default=list(WORDINGS))
    p.add_argument("--name", default=None, help="default: checkpoint file name")
    p.add_argument("--G", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_rows", type=int, default=64, help="rows sampled at once (GTX 1650: 64)")
    p.add_argument("--n_pairs", type=int, default=None, help="first N held-out sums only (smoke test)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    name = args.name or os.path.splitext(os.path.basename(args.checkpoint))[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    model, _ = gt.load_model(args.checkpoint, device)
    model.eval()
    pairs = eval_pairs()[:args.n_pairs]
    t0 = time.time()

    results = {}
    for method in args.methods:
        results[method] = {}
        for w in args.wordings:
            t1 = time.time()
            s = run(model, method, w, pairs, args.G, args.temperature, args.top_k, 0, args.max_rows)
            results[method][w] = s
            print(f"{name} | {method:6s} {w:8s} success {s['success']:6.1%}  format {s['format']:6.1%}  "
                  f"({time.time() - t1:.0f} s)  e.g. {s['examples'][0]['text'][:70]!r}", flush=True)

    out = {"checkpoint": os.path.basename(args.checkpoint), "n_pairs": len(pairs), "G": args.G,
           "temperature": args.temperature, "top_k": args.top_k, "wordings": WORDINGS, "cues": CUES,
           "results": results, "sec": round(time.time() - t0)}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"wording_{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"{out['sec']} s | {os.path.relpath(path, ROOT)}")
