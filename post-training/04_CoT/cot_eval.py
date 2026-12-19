"""7.4: measure a CoT checkpoint.

1. Success on the 99 held-out 2-digit sums (the 6.17 set) x G samples, scored with cot_reward, and every wrong
   answer sorted into its FIRST error in the trace:
     no_format  no </think>, or the ones/tens lines can't be parsed
     copy       ones/tens line uses digits that are not the prompt's digits  ("49 + 97" -> "ones: 9 + 0")
     carry_in   tens line's "+ c" is not the ones line's carry
     digit_sum  a single-digit sum, write or carry is wrong                 ("3 + 5 = 7")
     hundreds   hundreds line missing although carry 1 (or present although carry 0)
     answer     the trace is fully right but "Answer:" is not what it says
   plus "lucky": correct Answer although the trace is wrong.
2. Loss on cot_test (CoT val traces) and chat_test (short chats): alignment tax vs dpo.pt.
3. Think leak: share of chat prompts (chat_test) whose answer starts with <think>.

    python cot_eval.py --checkpoint path/to/model.pt [--name cot_sft]
    python cot_eval.py --task direct --checkpoint ...     # the no-trace control: kinds correct / wrong / no_format
Writes results/cot_eval_<name>.json and results/cot_eval_<name>_answers.csv.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "03_GRPO"))
import grpo_train as gt                                        # noqa: E402  (also puts 01_SFT + pretraining on the path)
from sft_loader import SFTLoader                               # noqa: E402  (01_SFT)
from cot_task import cot_reward, direct_reward, eval_pairs, make_direct_prompt, make_prompt   # noqa: E402

STOP = torch.tensor(gt.STOP_IDS)
ONES = re.compile(r"ones: (\d+) \+ (\d+) = (\d+), write (\d+), carry (\d+)")
TENS = re.compile(r"tens: (\d+) \+ (\d+) \+ (\d+) = (\d+), write (\d+), carry (\d+)")


@torch.no_grad()
def sample_many(model, prompts, G, max_new, temperature, top_k, generator, max_rows=256):
    """G answers for each prompt. All prompts in one chunk must have the same token length (true for
    'What is a + b? ...' because every number < 1000 is one token). Batching all prompts together instead of
    one group at a time is what makes ~50-token traces affordable in GRPO.
    Returns a list (one per prompt) of (texts, new tokens (G, n)); rows after their stop token hold IM_END."""
    device = next(model.parameters()).device
    stop = STOP.to(device)
    per_chunk = max(1, max_rows // G)
    out = []
    for c in range(0, len(prompts), per_chunk):
        chunk = prompts[c:c + per_chunk]
        P = len(chunk[0])
        if any(len(p) != P for p in chunk):                     # different lengths: one prompt at a time
            for p in chunk:
                out += sample_many(model, [p], G, max_new, temperature, top_k, generator, G)
            continue
        idx = torch.tensor(chunk, device=device).repeat_interleave(G, dim=0)    # (len(chunk) * G, P)
        done = torch.zeros(idx.shape[0], dtype=torch.bool, device=device)
        for _ in range(max_new):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(idx)[0][:, -1, :]
            logits = logits.float() / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -torch.inf
            nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=generator)
            nxt[done] = gt.IM_END
            idx = torch.cat([idx, nxt], dim=1)
            done |= torch.isin(nxt.squeeze(1), stop)
            if done.all():
                break
        new = idx[:, P:]
        for j in range(len(chunk)):
            rows = new[j * G:(j + 1) * G]
            texts = []
            for row in rows.tolist():
                cut = next((i for i, t in enumerate(row) if t in gt.STOP_IDS), len(row))
                texts.append(gt.tok.decode(row[:cut]))
            out.append((texts, rows))
    return out


def classify(text, a, b):
    """First error in the trace (see module docstring), 'correct' or 'lucky'."""
    ok = cot_reward(text, a + b) == 1.0
    o, t = ONES.search(text), TENS.search(text)
    if "</think>" not in text or not o or not t:
        return "lucky" if ok else "no_format"
    x0, y0, s0, w0, c0 = map(int, o.groups())
    x1, y1, cin, s1, w1, c1 = map(int, t.groups())
    if (x0, y0, x1, y1) != (a % 10, b % 10, a // 10, b // 10):
        err = "copy"
    elif cin != c0:
        err = "carry_in"
    elif s0 != x0 + y0 or (w0, c0) != (s0 % 10, s0 // 10) or s1 != x1 + y1 + cin or (w1, c1) != (s1 % 10, s1 // 10):
        err = "digit_sum"
    elif ("hundreds:" in text) != (c1 == 1):
        err = "hundreds"
    else:
        err = None                                              # trace right, so it says a + b
    if ok:
        return "correct" if err is None else "lucky"
    return err or "answer"                                      # right trace, wrong Answer line


def classify_direct(text, a, b):
    if not re.search(r"Answer: -?\d+", text):
        return "no_format"
    return "correct" if direct_reward(text, a + b) == 1.0 else "wrong"


# task -> (prompt, reward, classify, text that would mean the format leaked into chat)
TASKS = {"cot": (make_prompt, cot_reward, classify, "<think>"),
         "direct": (make_direct_prompt, direct_reward, classify_direct, "Answer:")}


@torch.no_grad()
def split_loss(model, data_dir, split, batch_size=8, T=256):
    """Mean loss over the assistant tokens of every example in data_dir/{split}_* (one pass, fixed order)."""
    device = next(model.parameters()).device
    loader = SFTLoader(data_dir, split, batch_size, T, device, seed=0)
    n = loader.n_conv // batch_size
    total = 0.0
    for _ in range(n):
        x, y = loader.get_batch()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item()
    return total / n


@torch.no_grad()
def think_leak(model, data_dir, n=50, marker="<think>"):
    """Share of chat_test first user turns whose greedy answer starts with `marker` (<think>, or <tool> in step 8)."""
    device = next(model.parameters()).device
    loader = SFTLoader(data_dir, "chat_test", 1, 256, "cpu")
    header = gt.tok.encode_ordinary("assistant\n")
    leaks, examples = 0, []
    for i in range(min(n, loader.n_conv)):
        ids = loader.tokens[loader.offsets[i]:loader.offsets[i + 1]].tolist()
        k = next(j for j in range(len(ids)) if ids[j] == gt.IM_START and ids[j + 1:j + 1 + len(header)] == header)
        x = torch.tensor([ids[:k + 1 + len(header)]], device=device)
        for _ in range(6):                                       # "<think>" is 3 tokens, "<tool>" 4
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                nxt = model(x)[0][:, -1, :].float().argmax(-1, keepdim=True)
            x = torch.cat([x, nxt], 1)
        start = gt.tok.decode(x[0, k + 1 + len(header):].tolist())
        leaks += start.startswith(marker)
        if i < 3:
            examples.append(start)
    return leaks / min(n, loader.n_conv), examples


def evaluate_cot(model, pairs, G=8, max_new=80, temperature=0.7, top_k=50, seed=0, max_rows=256,
                 task="cot"):
    """Success + error types on (a, b) pairs. Returns (summary dict, rows for the CSV)."""
    prompt_fn, reward_fn, classify_fn, _ = TASKS[task]
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    prompts = [gt.build_prompt(prompt_fn(a, b)) for a, b in pairs]
    results = sample_many(model, prompts, G, max_new, temperature, top_k, g, max_rows)
    rows, counts = [], {}
    for (a, b), (texts, new) in zip(pairs, results):
        stopped = torch.isin(new, STOP.to(new.device)).any(1).tolist()
        for j, text in enumerate(texts):
            kind = classify_fn(text, a, b)
            counts[kind] = counts.get(kind, 0) + 1
            rows.append({"a": a, "b": b, "answer": a + b, "sample": j, "reward": reward_fn(text, a + b),
                         "kind": kind, "stopped": int(stopped[j]), "text": text})
    n = len(rows)
    summary = {"success": sum(r["reward"] for r in rows) / n, "stopped": sum(r["stopped"] for r in rows) / n,
               "n_answers": n, "kinds": {k: counts[k] / n for k in sorted(counts)}}
    for name, sel in [("carry", lambda a, b: a % 10 + b % 10 >= 10), ("no_carry", lambda a, b: a % 10 + b % 10 < 10)]:
        sub = [r for r in rows if sel(r["a"], r["b"])]
        summary[f"success_{name}"] = sum(r["reward"] for r in sub) / max(1, len(sub))
    return summary, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", choices=list(TASKS), default="cot")
    p.add_argument("--name", default=None, help="results file name (default: checkpoint file name)")
    p.add_argument("--data_dir", default=None, help="default: data/<task>")
    p.add_argument("--G", type=int, default=8)
    p.add_argument("--max_new", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_rows", type=int, default=256, help="rows sampled at once (GTX 1650: 64)")
    p.add_argument("--n_pairs", type=int, default=None, help="only the first N held-out pairs (smoke test)")
    args = p.parse_args()
    args.data_dir = args.data_dir or os.path.join(HERE, "data", args.task)
    own = f"{args.task}_test"

    name = args.name or os.path.splitext(os.path.basename(args.checkpoint))[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    model, _ = gt.load_model(args.checkpoint, device)
    model.eval()
    t0 = time.time()

    pairs = eval_pairs()[:args.n_pairs]
    summary, rows = evaluate_cot(model, pairs, args.G, args.max_new, args.temperature, args.top_k,
                                 max_rows=args.max_rows, task=args.task)
    summary[f"{own}_loss"] = split_loss(model, args.data_dir, own)
    summary["chat_test_loss"] = split_loss(model, args.data_dir, "chat_test")
    summary["format_leak"], leak_examples = think_leak(model, args.data_dir, marker=TASKS[args.task][3])
    summary.update(checkpoint=os.path.basename(args.checkpoint), n_pairs=len(pairs), G=args.G,
                   temperature=args.temperature, sec=round(time.time() - t0))

    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"cot_eval_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, f"cot_eval_{name}_answers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{name}: held-out 2-digit success {summary['success']:.1%} (carry {summary['success_carry']:.1%}, "
          f"no carry {summary['success_no_carry']:.1%}), stopped {summary['stopped']:.1%}, "
          f"{len(pairs)} pairs x {args.G}")
    print("  answer kinds: " + ", ".join(f"{k} {v:.1%}" for k, v in summary["kinds"].items()))
    print(f"  loss {own} {summary[f'{own}_loss']:.4f} | chat_test {summary['chat_test_loss']:.4f} | "
          f"format leak on chat {summary['format_leak']:.0%} (e.g. {leak_examples[0]!r})")
    for r in rows[:2 * args.G:args.G]:
        print(f"  --- {r['a']} + {r['b']} = {r['answer']} [{r['kind']}]\n{r['text']}")
    print(f"  {summary['sec']} s | results/cot_eval_{name}.json")
