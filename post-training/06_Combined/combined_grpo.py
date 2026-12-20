"""Step 9b GRPO: one run over a mix of CoT addition, tool calling and letter counting (spell first).

The loop is 04_CoT/cot_grpo.train, as for the separate branches. Every step draws its prompts at random from the three
tasks, and every task keeps its own sampler, reward and error types:
  cot       cot_reward (final answer)
  tools     tool_reward (valid call + final answer), real tool loop, inserted <result> tokens masked
  letters   process reward: spelling, count and answer must all be right (right answers with a wrong spelling are common)
900 steps by default, so each task gets about as many updates as in its own 300-step branch.

An item is ((task, a), b): the task name travels with the item through the loop.
"""
import argparse
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "05_Tools"))
sys.path.append(os.path.join(HERE, "..", "04_CoT"))
from cot_grpo import cot_hooks, gt, train          # noqa: E402
from tasks import TASKS                            # noqa: E402
from tool_grpo import tool_hooks                   # noqa: E402

NAMES = ("cot", "tools", "letters")


def task_of(prompt_ids):
    text = gt.tok.decode(list(prompt_ids))
    if "Use the calculator." in text:
        return "tools"
    return "letters" if "How many times does the letter" in text else "cot"


def combined_hooks(temperature, top_k, max_rows):
    hooks = {"cot": cot_hooks(TASKS["cot"].max_new, temperature, top_k, max_rows, "cot"),
             "tools": tool_hooks(40, temperature, top_k, max_rows),
             "letters": cot_hooks(TASKS["letters_spellfirst"].max_new, temperature, top_k, max_rows,
                                  "letters_spellfirst")}

    def make_prompt(a, b):
        return hooks[a[0]]["make_prompt"](a[1], b)

    def classify(text, a, b):
        return hooks[a[0]]["classify"](text, a[1], b)

    def reward(text, item):
        (name, a), b = item
        if name == "letters":
            return float(hooks[name]["classify"](text, a, b) == "correct")
        return hooks[name]["reward"](text, a + b)

    def sample(policy, prompts, G, gen):
        names, out = [task_of(p) for p in prompts], [None] * len(prompts)
        for name in NAMES:                                          # one batch per task: equal prompt lengths
            where = [i for i, n in enumerate(names) if n == name]
            if where:
                for i, res in zip(where, hooks[name]["sample"](policy, [prompts[i] for i in where], G, gen)):
                    out[i] = res
        return out

    def evaluate(policy, items, G, seed):
        groups, kinds, per_task = {}, {}, {}
        for name in NAMES:
            sub = [(a[1], b) for a, b in items if a[0] == name]
            if not sub:
                continue
            s, rows = hooks[name]["evaluate"](policy, sub, G, seed)
            per_task[name] = s["success"]
            for i, r in enumerate(rows):
                groups.setdefault(((name, r["a"]), r["b"]), []).append({**r, "a": (name, r["a"])})
            kinds.update({f"{name}/{k}": round(v, 3) for k, v in s["kinds"].items()})
        rows = [r for item in items for r in groups[item]]
        n = len(rows)
        return {"success": sum(r["reward"] for r in rows) / n, "stopped": sum(r["stopped"] for r in rows) / n,
                "kinds": kinds, "per_task": per_task}, rows

    return dict(make_prompt=make_prompt, classify=classify, reward=reward, answer=lambda a, b: (a, b), sample=sample,
                evaluate=evaluate, marker="Answer:")


def mixed_items(split):
    """split 0 = train, 1 = val, the three tasks interleaved (val: the first items cover every task)."""
    parts = [[((name, a), b) for a, b in TASKS["letters_spellfirst" if name == "letters" else "cot"].splits()[split]]
             for name in NAMES]
    return [item for group in zip(*parts) for item in group]


if __name__ == "__main__":
    PRESETS = {
        "local": dict(steps=6, prompts=3, G=4, lr=1e-5, warmup_steps=2, eval_n=6, eval_interval=3, max_rows=32),
        "cloud": dict(steps=900, prompts=16, G=16, lr=2e-6, warmup_steps=10, eval_n=51, eval_interval=75,
                      max_rows=256),
    }
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="local")
    p.add_argument("--name", default=None)
    p.add_argument("--sft", required=True, help="combined SFT checkpoint to start from")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--prompts", type=int, default=None)
    p.add_argument("--G", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--kl_coef", type=float, default=0.04)
    p.add_argument("--eval_n", type=int, default=None)
    p.add_argument("--eval_G", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    cfg = PRESETS[args.preset]
    steps, prompts = args.steps or cfg["steps"], args.prompts or cfg["prompts"]
    G, lr, eval_n = args.G or cfg["G"], args.lr or cfg["lr"], args.eval_n or cfg["eval_n"]
    name = args.name or f"combined_grpo_{args.preset}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(HERE, "data", "models")
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    policy, ref, config = gt.load_policy_and_reference(args.sft, device)
    items = mixed_items(0)
    random.Random(0).shuffle(items)
    print(f"combined GRPO {args.preset} | {prompts} prompts x G={G} | {steps} steps | {len(items):,} train items | "
          f"lr {lr:.0e} | kl {args.kl_coef} | eval {eval_n} val items x {args.eval_G}")
    t0 = time.time()
    train(policy, ref, config, items, mixed_items(1)[:eval_n], steps=steps, prompts_per_step=prompts, G=G,
          task=combined_hooks(args.temperature, args.top_k, cfg["max_rows"]), lr=lr, warmup_steps=cfg["warmup_steps"],
          inner_steps=1, clip_eps=0.2, kl_coef=args.kl_coef, eval_G=args.eval_G, eval_interval=cfg["eval_interval"],
          log_path=os.path.join(out_dir, f"log_{name}.csv"), save_path=os.path.join(out_dir, f"{name}.pt"),
          seed=args.seed, reward_mode="answer")                     # "answer" = use the reward hook above
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {peak:.2f} GB")
