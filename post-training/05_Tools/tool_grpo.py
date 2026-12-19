"""Step 8: GRPO on tool-calling addition, starting from the tool SFT checkpoint.

The loop is 04_CoT/cot_grpo.train (identical algorithm, logging and eval cadence as the CoT cell); only the
task hooks differ:
  - prompt "What is a + b? Use the calculator."
  - sampling runs the real tool loop (tool_eval.sample_with_tools); the inserted <result> tokens have mask 0,
    so they get no ratio, advantage or KL: the policy is only trained on tokens it sampled itself
  - reward: tool_reward (valid calc call + last integer after </result> == a + b);
    --reward process = classify == "correct" (here the same thing: the call must be exactly calc(a+b))
  - monitoring eval on the 200 val pairs; the 99 held-out pairs only in tool_eval.py at the end
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "04_CoT"))
from cot_grpo import gt, train                                           # noqa: E402
from tool_eval import evaluate_tools, sample_with_tools                  # noqa: E402
from tool_task import classify, make_prompt, split_pairs, tool_reward    # noqa: E402


def tool_hooks(max_new, temperature, top_k, max_rows):
    def sample(policy, prompts, G, gen):
        return sample_with_tools(policy, prompts, G, max_new, temperature, top_k, gen, max_rows)

    def evaluate(policy, pairs, G, seed):
        return evaluate_tools(policy, pairs, G, max_new, temperature, top_k, seed=seed, max_rows=max_rows)

    return dict(make_prompt=make_prompt, sample=sample, reward=tool_reward, classify=classify,
                marker="</result>", evaluate=evaluate)


if __name__ == "__main__":
    PRESETS = {
        "local": dict(steps=6, prompts=4, G=8, lr=1e-5, warmup_steps=2, eval_n=8, eval_interval=3, max_rows=64),
        "cloud": dict(steps=300, prompts=16, G=16, lr=2e-6, warmup_steps=10, eval_n=50, eval_interval=25,
                      max_rows=256),
    }
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="local")
    p.add_argument("--name", default=None, help="file name for log/checkpoint (default: tool_grpo_<preset>)")
    p.add_argument("--sft", required=True, help="tool SFT checkpoint to start from")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--prompts", type=int, default=None)
    p.add_argument("--G", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max_new", type=int, default=40, help="tokens before the call (call = 14)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--inner_steps", type=int, default=1)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_coef", type=float, default=0.04)
    p.add_argument("--reward", choices=["answer", "process"], default="answer")
    p.add_argument("--eval_n", type=int, default=None)
    p.add_argument("--eval_G", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    cfg = PRESETS[args.preset]
    steps, prompts = args.steps or cfg["steps"], args.prompts or cfg["prompts"]
    G, lr, eval_n = args.G or cfg["G"], args.lr or cfg["lr"], args.eval_n or cfg["eval_n"]
    name = args.name or f"tool_grpo_{args.preset}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(HERE, "data", "models")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"log_{name}.csv")
    save_path = os.path.join(out_dir, f"{name}.pt")

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    policy, ref, config = gt.load_policy_and_reference(args.sft, device)
    train_pairs, val_pairs = split_pairs()
    print(f"tool GRPO {args.preset} | {prompts} prompts x G={G} = {prompts * G} samples/step | {steps} steps | "
          f"reward {args.reward} | lr {lr:.0e} | kl {args.kl_coef} | eval {eval_n} val pairs x {args.eval_G} | "
          f"{log_path}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train(policy, ref, config, train_pairs, val_pairs[:eval_n], steps=steps, prompts_per_step=prompts, G=G,
          task=tool_hooks(args.max_new, args.temperature, args.top_k, cfg["max_rows"]), lr=lr,
          warmup_steps=cfg["warmup_steps"], inner_steps=args.inner_steps, clip_eps=args.clip_eps,
          kl_coef=args.kl_coef, eval_G=args.eval_G, eval_interval=cfg["eval_interval"], log_path=log_path,
          save_path=save_path, seed=args.seed, reward_mode=args.reward)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {peak:.2f} GB")
