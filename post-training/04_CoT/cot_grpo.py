"""7.5: GRPO on CoT addition, starting from the CoT SFT checkpoint.

Same algorithm and loss as 03_GRPO/grpo_train.py (imported, not copied; that file is unchanged so the plain-GRPO
cell stays reproducible). Differences:
  - problems: random CoT training pairs (0..99, the 99 held-out eval pairs excluded) with "Show your steps."
  - reward (--reward):
      answer   cot_reward: </think> present + last integer after it == a + b (default; only the outcome)
      process  1.0 only if the answer is right AND every trace line is right (cot_eval.classify == "correct"),
               so a right answer behind a wrong trace ("lucky") earns 0. Use if "lucky" grows under `answer`:
               the answer reward never looks inside <think>, only the KL keeps the trace honest.
    Both are logged every step: `lucky` = right answer with a wrong trace, `trace_ok` = fully right.
  - max_new 80 (a trace is ~50 tokens)
  - sampling batched over ALL prompts of a step (cot_eval.sample_many): one 256-row batch instead of 16 groups
    one after another, else ~50-token traces would make a step ~5x slower than plain GRPO
  - monitoring eval on the 200 CoT val pairs (cot_test), not on the held-out pairs: those are only scored at the
    end by cot_eval.py, so no choice made during training can leak into the final number
"""
import argparse
import os
import random
import sys
import time

import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "03_GRPO"))
import grpo_train as gt                                         # noqa: E402
from cot_eval import evaluate_cot, sample_many                  # noqa: E402
from tasks import TASKS                                         # noqa: E402


def cot_hooks(max_new, temperature, top_k, max_rows, task="cot"):
    """The task-specific pieces of the loop. 05_Tools/tool_grpo.py passes its own (same keys), so CoT and tool
    calling run the identical GRPO loop.
      make_prompt(a, b) -> question       sample(policy, prompts, G, gen) -> [(texts, new, gen_mask)] per prompt
      reward(text, answer) -> 0/1         classify(text, a, b) -> kind ("correct" = fully right)
      answer(a, b) -> correct integer (default a + b)
      marker: format string counted in `format`   evaluate(policy, pairs, G, seed) -> (summary, rows)"""
    def sample(policy, prompts, G, gen):
        return [(texts, new, gt.answer_mask(new))
                for texts, new in sample_many(policy, prompts, G, max_new, temperature, top_k, gen, max_rows)]

    def evaluate(policy, pairs, G, seed):
        return evaluate_cot(policy, pairs, G, max_new, temperature, top_k, seed=seed, max_rows=max_rows,
                            task=task)

    t = TASKS[task]
    return dict(make_prompt=t.prompt, sample=sample, reward=t.reward, classify=t.classify, answer=t.answer,
                marker=t.fmt, evaluate=evaluate)


def train(policy, ref, config, train_pairs, val_pairs, steps, prompts_per_step, G, task, lr, warmup_steps,
          inner_steps, clip_eps, kl_coef, eval_G, eval_interval, log_path, save_path, seed, reward_mode="answer"):
    assert reward_mode in ("answer", "process")
    device = next(policy.parameters()).device
    samples_path = os.path.splitext(log_path)[0] + "_samples.txt"
    optimizer = torch.optim.AdamW(**gt.configure_optimizer(model=policy, lr=lr, weight_decay=0.0,
                                                           betas=(0.9, 0.95), fused=device.type == "cuda"))
    min_lr = 0.1 * lr
    answer = task.get("answer", lambda a, b: a + b)
    rng = random.Random(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    stop = torch.tensor(gt.STOP_IDS, device=device)

    def run_eval(header):
        policy.eval()
        ev, rows = task["evaluate"](policy, val_pairs, eval_G, seed=0)
        policy.train()
        with open(samples_path, "a", encoding="utf-8") as f:
            f.write(f"===== {header} | val success {ev['success']:.1%} | kinds {ev['kinds']} =====\n")
            for r in rows[:4 * eval_G:eval_G]:
                f.write(f"Q: {task['make_prompt'](r['a'], r['b'])} (= {r['answer']}) [{r['kind']}]\n{r['text']}\n---\n")
            f.write("\n")
        return ev

    with open(log_path, "w") as f:
        f.write("step,reward,format,lucky,trace_ok,signal_frac,loss,kl,clip_frac,answer_len,stopped,"
                "eval_success,eval_stopped,lr,grad_norm,sec\n")
    open(samples_path, "w").close()
    base = run_eval("start checkpoint, before GRPO")
    print(f"start checkpoint: val success {base['success']:.1%}, stopped {base['stopped']:.1%}, kinds {base['kinds']}")

    pbar = tqdm(range(steps))
    for step in pbar:
        t0 = time.time()

        # 1-2: sample every prompt's group in one batch, rewards, advantages
        batch = [rng.choice(train_pairs) for _ in range(prompts_per_step)]
        prompts = [gt.build_prompt(task["make_prompt"](a, b)) for a, b in batch]
        policy.eval()
        results = task["sample"](policy, prompts, G, gen)
        policy.train()
        groups, all_r, fmt, kinds, lens, stops = [], [], [], [], [], []
        for (a, b), p_ids, (texts, new, mask) in zip(batch, prompts, results):
            ks = [task["classify"](t, a, b) for t in texts]
            if reward_mode == "process":
                rs = [1.0 if k == "correct" else 0.0 for k in ks]
            else:
                rs = [task["reward"](t, answer(a, b)) for t in texts]
            all_r += rs
            kinds += ks
            fmt += [task["marker"] in t for t in texts]
            lens.append(mask.sum(1).mean().item())                 # tokens the model wrote
            stops.append((torch.isin(new, stop) & (mask > 0)).any(1).float().mean().item())
            if len(set(rs)) > 1:                                   # all-equal group: A = 0, nothing to learn
                groups.append((p_ids, new, gt.advantages(rs), mask))

        # 3: old (sampler) and reference log-probs, once
        with torch.no_grad():
            olds = [gt.token_logprobs(policy, p, n) for p, n, _, _ in groups]
            refs = [gt.token_logprobs(ref, p, n) for p, n, _, _ in groups]

        # 4: policy updates, one group per backward (keeps memory at one group's activations)
        new_lr = gt.get_lr(step=step, max_lr=lr, min_lr=min_lr, warmup_steps=warmup_steps, max_steps=steps)
        for g in optimizer.param_groups:
            g["lr"] = new_lr
        loss_val, kl_val, clip_val, norm = 0.0, 0.0, 0.0, 0.0
        if groups:
            for _ in range(inner_steps):
                optimizer.zero_grad()
                loss_val, kl_val, clip_val = 0.0, 0.0, 0.0
                for (p_ids, new, A, mask), lo, lr_ in zip(groups, olds, refs):
                    logp = gt.token_logprobs(policy, p_ids, new)
                    loss, m = gt.grpo_loss(logp, lo, lr_, A, mask, clip_eps, kl_coef)
                    (loss / len(groups)).backward()
                    loss_val += loss.item() / len(groups)
                    kl_val += m["kl"] / len(groups)
                    clip_val += m["clip_frac"] / len(groups)
                norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item()
                optimizer.step()

        mean_r = sum(all_r) / len(all_r)
        lucky = kinds.count("lucky") / len(kinds)
        trace_ok = kinds.count("correct") / len(kinds)
        signal = len(groups) / prompts_per_step
        sec = time.time() - t0
        pbar.set_postfix(reward=f"{mean_r:.3f}", fmt=f"{sum(fmt) / len(fmt):.2f}", lucky=f"{lucky:.2f}", signal=f"{signal:.2f}",
                         kl=f"{kl_val:.4f}", len=f"{sum(lens) / len(lens):.1f}", s=f"{sec:.1f}")

        ev = None
        if (step + 1) % eval_interval == 0 or step == steps - 1:
            ev = run_eval(f"step {step}")
            tqdm.write(f"step {step}: val success {ev['success']:.1%} (start {base['success']:.1%}), "
                       f"stopped {ev['stopped']:.1%}, kinds {ev['kinds']}")
            gt.save_checkpoint(save_path, policy, config, step, ev)

        with open(log_path, "a") as f:
            evs = f"{ev['success']},{ev['stopped']}" if ev else ","
            f.write(f"{step},{mean_r},{sum(fmt) / len(fmt)},{lucky},{trace_ok},{signal},{loss_val},{kl_val},{clip_val},"
                    f"{sum(lens) / len(lens)},{sum(stops) / len(stops)},{evs},{new_lr},{norm},{sec:.2f}\n")
    return policy


if __name__ == "__main__":
    PRESETS = {
        # GTX 1650 smoke test
        "local": dict(steps=6, prompts=4, G=8, lr=1e-5, warmup_steps=2, eval_n=8, eval_interval=3, max_rows=64),
        # A100: 16 prompts x 16 answers = 256 samples/step, same as plain GRPO
        "cloud": dict(steps=300, prompts=16, G=16, lr=2e-6, warmup_steps=10, eval_n=50, eval_interval=25,
                      max_rows=256),
    }
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="local")
    p.add_argument("--name", default=None, help="file name for log/checkpoint (default: cot_grpo_<preset>)")
    p.add_argument("--task", choices=list(TASKS), default="cot", help="see tasks.py")
    p.add_argument("--sft", required=True, help="CoT SFT checkpoint to start from")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--prompts", type=int, default=None)
    p.add_argument("--G", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max_new", type=int, default=None, help="default: tasks.py")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--inner_steps", type=int, default=1)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_coef", type=float, default=0.04)
    p.add_argument("--reward", choices=["answer", "process"], default="answer",
                   help="answer: final answer only; process: answer and every trace line must be right")
    p.add_argument("--eval_n", type=int, default=None, help="CoT val pairs for monitoring")
    p.add_argument("--eval_G", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    args.max_new = args.max_new or TASKS[args.task].max_new

    cfg = PRESETS[args.preset]
    steps, prompts = args.steps or cfg["steps"], args.prompts or cfg["prompts"]
    G, lr, eval_n = args.G or cfg["G"], args.lr or cfg["lr"], args.eval_n or cfg["eval_n"]
    name = args.name or f"{args.task}_grpo_{args.preset}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(HERE, "data", "models")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"log_{name}.csv")
    save_path = os.path.join(out_dir, f"{name}.pt")

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    policy, ref, config = gt.load_policy_and_reference(args.sft, device)
    train_pairs, val_pairs, _ = TASKS[args.task].splits()
    print(f"GRPO task={args.task} {args.preset} | {prompts} prompts x G={G} = {prompts * G} samples/step | {steps} steps | "
          f"{len(train_pairs)} train pairs | reward {args.reward} | lr {lr:.0e} | kl {args.kl_coef} | max_new {args.max_new} | "
          f"eval {eval_n} val pairs x {args.eval_G} | {log_path}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    task = cot_hooks(args.max_new, args.temperature, args.top_k, cfg["max_rows"], args.task)
    train(policy, ref, config, train_pairs, val_pairs[:eval_n], steps=steps, prompts_per_step=prompts, G=G,
          task=task, lr=lr, warmup_steps=cfg["warmup_steps"], inner_steps=args.inner_steps,
          clip_eps=args.clip_eps, kl_coef=args.kl_coef, eval_G=args.eval_G, eval_interval=cfg["eval_interval"],
          log_path=log_path, save_path=save_path, seed=args.seed, reward_mode=args.reward)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {peak:.2f} GB")
