"""Step 8: generation with a real tool loop, and the evaluation of a tool-calling checkpoint.

sample_with_tools, per batch of prompts (all prompts the same token length, as in cot_eval.sample_many):
  phase 1  sample until each row emits a stop token (<|im_end|> ...) or its text ends with "</tool>"
  tool     for rows that called: run_tool(text) -> append the encoded "\\n<result>R</result>\\n" segment
  phase 2  continue those rows (bucketed by exact length, so no padding is ever attended to) until a stop token
At most one tool call per answer: a second "</tool>" in phase 2 gets no result.

Every answer comes back as tokens + a mask: 1 on tokens the MODEL wrote (up to and including its stop token),
0 on the inserted result and on padding. GRPO must use this mask, not answer_mask: the result tokens were not
sampled from the policy, so they get no log-prob ratio, no advantage, no KL.

    python tool_eval.py --checkpoint path/to/model.pt [--name tool_sft]
Writes results/tool_eval_<name>.json and results/tool_eval_<name>_answers.csv.
"""
import argparse
import csv
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "04_CoT"))
sys.path.append(os.path.join(HERE, "..", "03_GRPO"))
import grpo_train as gt                                                         # noqa: E402
from cot_eval import split_loss, think_leak                                     # noqa: E402
from tool_task import CALL_END, classify, eval_pairs, make_prompt, result_text, run_tool, tool_reward  # noqa: E402


@torch.no_grad()
def _generate(model, seqs, max_new, temperature, top_k, generator, stop_on_call):
    """seqs: equal-length token lists. Returns per row (new tokens, ended_with_call)."""
    device = next(model.parameters()).device
    stop = torch.tensor(gt.STOP_IDS, device=device)
    P = len(seqs[0])
    idx = torch.tensor(seqs, device=device)
    R = idx.shape[0]
    done = torch.zeros(R, dtype=torch.bool, device=device)
    called = [False] * R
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
        if stop_on_call:
            for r in range(R):
                if not done[r] and gt.tok.decode(idx[r, -6:].tolist()).endswith(CALL_END):
                    done[r] = True
                    called[r] = True
        if done.all():
            break
    out = []
    for r, row in enumerate(idx[:, P:].tolist()):
        cut = next((i + 1 for i, t in enumerate(row) if t in gt.STOP_IDS), len(row))
        if called[r]:
            text_len = next(i + 1 for i in range(len(row)) if gt.tok.decode(row[:i + 1]).endswith(CALL_END))
            cut = min(cut, text_len)
        out.append((row[:cut], called[r]))
    return out


@torch.no_grad()
def sample_with_tools(model, prompts, G, max_new, temperature, top_k, generator, max_rows=256, max_new_after=20):
    """G answers per prompt with the tool loop. Returns one (texts, new (G, n), gen_mask (G, n)) per prompt;
    texts include the inserted result segment."""
    device = next(model.parameters()).device
    per_chunk = max(1, max_rows // G)
    out = []
    for c in range(0, len(prompts), per_chunk):
        chunk = prompts[c:c + per_chunk]
        assert all(len(p) == len(chunk[0]) for p in chunk), "prompts in a chunk must have equal length"
        rows = [list(p) for p in chunk for _ in range(G)]
        phase1 = _generate(model, rows, max_new, temperature, top_k, generator, stop_on_call=True)
        toks = [list(t) for t, _ in phase1]                       # answer tokens so far
        gen = [[1] * len(t) for t, _ in phase1]                   # 1 = written by the model
        cont = []
        for r, (t, called) in enumerate(phase1):
            if called:
                res = gt.tok.encode_ordinary(result_text(run_tool(gt.tok.decode(t))))
                toks[r] += res
                gen[r] += [0] * len(res)
                cont.append(r)
        buckets = {}
        for r in cont:
            buckets.setdefault(len(rows[r]) + len(toks[r]), []).append(r)
        for _, rs in sorted(buckets.items()):
            more = _generate(model, [rows[r] + toks[r] for r in rs], max_new_after, temperature, top_k,
                             generator, stop_on_call=False)
            for r, (t, _) in zip(rs, more):
                toks[r] += t
                gen[r] += [1] * len(t)
        n = max(len(t) for t in toks)
        for j in range(len(chunk)):
            sl = range(j * G, (j + 1) * G)
            new = torch.full((G, n), gt.IM_END, dtype=torch.long, device=device)
            mask = torch.zeros((G, n), dtype=torch.float32, device=device)
            texts = []
            for i, r in enumerate(sl):
                new[i, :len(toks[r])] = torch.tensor(toks[r], device=device)
                mask[i, :len(gen[r])] = torch.tensor(gen[r], dtype=torch.float32, device=device)
                body = [t for t in toks[r] if t not in gt.STOP_IDS]
                texts.append(gt.tok.decode(body))
            out.append((texts, new, mask))
    return out


def evaluate_tools(model, pairs, G=8, max_new=40, temperature=0.7, top_k=50, seed=0, max_rows=256):
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    prompts = [gt.build_prompt(make_prompt(a, b)) for a, b in pairs]
    results = sample_with_tools(model, prompts, G, max_new, temperature, top_k, g, max_rows)
    stop = torch.tensor(gt.STOP_IDS, device=device)
    rows, counts = [], {}
    for (a, b), (texts, new, mask) in zip(pairs, results):
        stopped = (torch.isin(new, stop) & (mask > 0)).any(1).tolist()
        for j, text in enumerate(texts):
            kind = classify(text, a, b)
            counts[kind] = counts.get(kind, 0) + 1
            rows.append({"a": a, "b": b, "answer": a + b, "sample": j, "reward": tool_reward(text, a + b),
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
    p.add_argument("--name", default=None)
    p.add_argument("--data_dir", default=os.path.join(HERE, "data", "tools"))
    p.add_argument("--G", type=int, default=8)
    p.add_argument("--max_new", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_rows", type=int, default=256, help="rows sampled at once (GTX 1650: 64)")
    p.add_argument("--n_pairs", type=int, default=None)
    args = p.parse_args()

    name = args.name or os.path.splitext(os.path.basename(args.checkpoint))[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    model, _ = gt.load_model(args.checkpoint, device)
    model.eval()
    t0 = time.time()

    pairs = eval_pairs()[:args.n_pairs]
    summary, rows = evaluate_tools(model, pairs, args.G, args.max_new, args.temperature, args.top_k,
                                   max_rows=args.max_rows)
    summary["tool_test_loss"] = split_loss(model, args.data_dir, "tool_test")
    summary["chat_test_loss"] = split_loss(model, args.data_dir, "chat_test")
    summary["tool_leak"], leak_examples = think_leak(model, args.data_dir, marker="<tool>")
    summary.update(checkpoint=os.path.basename(args.checkpoint), n_pairs=len(pairs), G=args.G,
                   temperature=args.temperature, sec=round(time.time() - t0))

    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"tool_eval_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, f"tool_eval_{name}_answers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{name}: held-out 2-digit success {summary['success']:.1%} (carry {summary['success_carry']:.1%}, "
          f"no carry {summary['success_no_carry']:.1%}), stopped {summary['stopped']:.1%}, "
          f"{len(pairs)} pairs x {args.G}")
    print("  answer kinds: " + ", ".join(f"{k} {v:.1%}" for k, v in summary["kinds"].items()))
    print(f"  loss tool_test {summary['tool_test_loss']:.4f} | chat_test {summary['chat_test_loss']:.4f} | "
          f"tool leak on chat {summary['tool_leak']:.0%} (e.g. {leak_examples[0]!r})")
    for r in rows[:2 * args.G:args.G]:
        print(f"  --- {r['a']} + {r['b']} = {r['answer']} [{r['kind']}]\n{r['text']}")
    print(f"  {summary['sec']} s | results/tool_eval_{name}.json")
