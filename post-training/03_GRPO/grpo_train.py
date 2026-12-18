"""GRPO on single-digit addition, starting from sft.pt (6.16).

One step:
  1. sample G answers for each of `prompts` fresh problems with the current policy (no grad)
  2. rewards -> group advantages; groups where all rewards are equal have A = 0 and are skipped
  3. logp_old (sampler) and logp_ref (frozen sft.pt) once, no grad
  4. `inner_steps` AdamW updates on the clipped GRPO loss + KL to the reference
Every eval_interval: success rate on a fixed set of problems (same seeds every time), samples, checkpoint.
"""
import argparse
import importlib.util
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):     # absent in Jupyter
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows pipes default to cp1252

HERE = os.path.dirname(os.path.abspath(__file__))
PRETRAIN = os.path.join(HERE, "..", "..", "pretraining")
SFT_DIR = os.path.join(HERE, "..", "01_SFT")
sys.path.append(SFT_DIR)      # before pretraining: SFT's prepare_data.py must win over pretraining's
sys.path.append(PRETRAIN)

_spec = importlib.util.spec_from_file_location("pretrain_train", os.path.join(PRETRAIN, "train.py"))
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)
get_lr, configure_optimizer = pt.get_lr, pt.configure_optimizer

from model import GPT
from prepare_data import format_chat, tok, EOT, IM_START, IM_END
from reward import make_problem, reward, eval_problems

STOP_IDS = (IM_END, IM_START, EOT)

def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt["config"]


def load_policy_and_reference(path, device):
    policy, config = load_model(path, device)
    ref, _ = load_model(path, device)
    ref.eval()
    ref.requires_grad_(False)
    return policy, ref, config


def build_prompt(question):
    """Chat prompt ending right after the assistant header, so the model writes the answer next."""
    ids, _ = format_chat([{"role": "user", "content": question}])
    return ids + [IM_START] + tok.encode_ordinary("assistant\n")


@torch.no_grad()
def sample_group(model, prompt_ids, G, max_new, temperature, top_k, generator):
    """G answers to one prompt in one batch. Returns (texts, new tokens (G, n))."""
    device = next(model.parameters()).device
    stop = torch.tensor(STOP_IDS, device=device)
    P = len(prompt_ids)
    idx = torch.tensor([prompt_ids], device=device).repeat(G, 1)
    done = torch.zeros(G, dtype=torch.bool, device=device)
    for _ in range(max_new):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = model(idx)[0][:, -1, :]
        logits = logits.float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -torch.inf
        nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=generator)
        nxt[done] = IM_END                                   # finished rows stay finished
        idx = torch.cat([idx, nxt], dim=1)
        done |= torch.isin(nxt.squeeze(1), stop)
        if done.all():
            break
    new = idx[:, P:]
    texts = []
    for row in new.tolist():
        cut = next((i for i, t in enumerate(row) if t in STOP_IDS), len(row))
        texts.append(tok.decode(row[:cut]))
    return texts, new

def advantages(rewards, eps=1e-4):
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)


def answer_mask(new):
    """1 on answer tokens up to and including the first stop token, 0 on the padding after it."""
    is_stop = torch.isin(new, torch.tensor(STOP_IDS, device=new.device)).int()
    return ((torch.cumsum(is_stop, dim=1) - is_stop) == 0).float()


def token_logprobs(model, prompt_ids, new):
    """log pi(token) for each generated token: (G, n)."""
    G, P = new.shape[0], len(prompt_ids)
    prompt = torch.tensor([prompt_ids], device=new.device).repeat(G, 1)
    idx = torch.cat([prompt, new], dim=1)
    with torch.autocast(device_type=new.device.type, dtype=torch.bfloat16):
        logits, _ = model(idx[:, :-1])
    logp = F.log_softmax(logits[:, P - 1:].float(), dim=-1)
    return logp.gather(-1, new.unsqueeze(-1)).squeeze(-1)


def grpo_loss(logp, logp_old, logp_ref, A, mask, clip_eps=0.2, kl_coef=0.04):
    A = A.to(logp.device).unsqueeze(1)
    ratio = torch.exp(logp - logp_old)
    surr = torch.min(ratio * A, ratio.clamp(1 - clip_eps, 1 + clip_eps) * A)
    d = logp_ref - logp
    kl = torch.exp(d) - d - 1                                # k3 estimator, >= 0
    per_tok = -(surr - kl_coef * kl)
    per_seq = (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)
    loss = per_seq.mean()
    n_tok = mask.sum()
    metrics = {
        "kl": ((kl * mask).sum() / n_tok).item(),
        "clip_frac": ((((ratio - 1).abs() > clip_eps).float() * mask).sum() / n_tok).item(),
    }
    return loss, metrics

@torch.no_grad()
def evaluate(model, problems, G, max_new, temperature, top_k):
    """Success rate on fixed problems; problem i always uses seed i, so evals are comparable.
    Same setup as the notebook baseline (G=8, seeds 0..n-1) -> sft.pt gives 7.8% on 50 problems at max_n=9."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    correct, total, stopped, examples = 0.0, 0, 0, []
    for i, (q, ans) in enumerate(problems):
        g = torch.Generator(device=device).manual_seed(i)
        texts, new = sample_group(model, build_prompt(q), G, max_new, temperature, top_k, g)
        rs = [reward(t, ans) for t in texts]
        correct += sum(rs)
        total += len(rs)
        stopped += torch.isin(new, torch.tensor(STOP_IDS, device=device)).any(1).sum().item()
        if i < 4:
            examples.append((q, ans, texts[0], rs[0]))
    model.train(was_training)
    return {"success": correct / total, "stopped": stopped / total}, examples


def write_samples(path, header, examples):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"===== {header} =====\n")
        for q, ans, text, r in examples:
            f.write(f"Q: {q} (= {ans})\nA [{r:.0f}]: {text}\n---\n")
        f.write("\n")


def save_checkpoint(path, raw_policy, config, step, val):
    """Weights only, same keys as sft.pt -> chat.py loads it."""
    ckpt = {"model": raw_policy.state_dict(), "config": config, "step": step, "val": val}
    torch.save(ckpt, path + ".tmp")
    os.replace(path + ".tmp", path)

def train(policy, ref, config, steps, prompts_per_step, G, max_n, max_new, temperature, top_k, lr,
          warmup_steps, inner_steps, clip_eps, kl_coef, eval_problems_list, eval_G, eval_interval,
          log_path, save_path, seed):
    device = next(policy.parameters()).device
    samples_path = os.path.splitext(log_path)[0] + "_samples.txt"
    optimizer = torch.optim.AdamW(**configure_optimizer(model=policy, lr=lr, weight_decay=0.0,
                                                        betas=(0.9, 0.95), fused=device.type == "cuda"))
    min_lr = 0.1 * lr
    prob_rng = random.Random(seed)                               # training problems: fresh every step
    gen = torch.Generator(device=device).manual_seed(seed)       # sampling randomness for training

    with open(log_path, "w") as f:
        f.write("step,reward,signal_frac,loss,kl,clip_frac,answer_len,stopped,"
                "eval_success,eval_stopped,lr,grad_norm,sec\n")
    open(samples_path, "w").close()

    base, ex = evaluate(policy, eval_problems_list, eval_G, max_new, temperature, top_k)
    print(f"start checkpoint, before GRPO: eval success {base['success']:.1%}, stopped {base['stopped']:.1%}")
    write_samples(samples_path, f"start checkpoint, before GRPO | success {base['success']:.1%}", ex)

    pbar = tqdm(range(steps))
    for step in pbar:
        t0 = time.time()

        policy.eval()
        groups, all_rewards, lens, stops = [], [], [], []
        for _ in range(prompts_per_step):
            q, ans = make_problem(prob_rng, max_n)
            prompt_ids = build_prompt(q)
            texts, new = sample_group(policy, prompt_ids, G, max_new, temperature, top_k, gen)
            rs = [reward(t, ans) for t in texts]
            all_rewards += rs
            mask = answer_mask(new)
            lens.append(mask.sum(1).mean().item())
            stops.append(torch.isin(new, torch.tensor(STOP_IDS, device=device)).any(1).float().mean().item())
            if len(set(rs)) > 1:                                 # all-equal group: A = 0, nothing to learn
                groups.append((prompt_ids, new, advantages(rs), mask))
        policy.train()

        # 3: old (sampler) and reference log-probs, once per batch
        with torch.no_grad():
            olds = [token_logprobs(policy, p, n) for p, n, _, _ in groups]
            refs = [token_logprobs(ref, p, n) for p, n, _, _ in groups]

        # 4: policy updates (only if at least one group has signal)
        new_lr = get_lr(step=step, max_lr=lr, min_lr=min_lr, warmup_steps=warmup_steps, max_steps=steps)
        for g in optimizer.param_groups:
            g["lr"] = new_lr
        loss_val, kl_val, clip_val, norm = 0.0, 0.0, 0.0, 0.0
        if groups:
            for _ in range(inner_steps):
                optimizer.zero_grad()
                loss_val, kl_val, clip_val = 0.0, 0.0, 0.0
                for (p_ids, new, A, mask), lo, lr_ in zip(groups, olds, refs):
                    logp = token_logprobs(policy, p_ids, new)
                    loss, m = grpo_loss(logp, lo, lr_, A, mask, clip_eps, kl_coef)
                    (loss / len(groups)).backward()
                    loss_val += loss.item() / len(groups)
                    kl_val += m["kl"] / len(groups)
                    clip_val += m["clip_frac"] / len(groups)
                norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item()
                optimizer.step()

        mean_r = sum(all_rewards) / len(all_rewards)
        signal = len(groups) / prompts_per_step
        sec = time.time() - t0
        pbar.set_postfix(reward=f"{mean_r:.3f}", signal=f"{signal:.2f}", kl=f"{kl_val:.4f}",
                         len=f"{sum(lens) / len(lens):.1f}", lr=f"{new_lr:.1e}")

        is_eval = (step + 1) % eval_interval == 0 or step == steps - 1
        ev = None
        if is_eval:
            ev, ex = evaluate(policy, eval_problems_list, eval_G, max_new, temperature, top_k)
            tqdm.write(f"step {step}: eval success {ev['success']:.1%} (start {base['success']:.1%}), "
                       f"stopped {ev['stopped']:.1%}, kl {kl_val:.4f}")
            write_samples(samples_path, f"step {step} | success {ev['success']:.1%}", ex)
            save_checkpoint(save_path, policy, config, step, ev)

        with open(log_path, "a") as f:
            evs = f"{ev['success']},{ev['stopped']}" if ev else ","
            f.write(f"{step},{mean_r},{signal},{loss_val},{kl_val},{clip_val},{sum(lens) / len(lens)},"
                    f"{sum(stops) / len(stops)},{evs},{new_lr},{norm},{sec:.2f}\n")
    return policy


if __name__ == "__main__":
    PRESETS = {
        # GTX 1650 smoke test: 4 prompts x 8 answers, high lr so something visibly moves
        "local": dict(steps=10, prompts=4, G=8, lr=1e-5, warmup_steps=2, eval_n=10, eval_interval=5),
        # A100: 16 prompts x 16 answers = 256 samples/step
        "cloud": dict(steps=300, prompts=16, G=16, lr=2e-6, warmup_steps=10, eval_n=50, eval_interval=25),
    }
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="local")
    p.add_argument("--name", default=None, help="file name for log/checkpoint (default: grpo_<preset>)")
    p.add_argument("--sft", default=os.path.join(SFT_DIR, "data", "models", "sft.pt"))
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--prompts", type=int, default=None, help="problems per step")
    p.add_argument("--G", type=int, default=None, help="answers per problem")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max_n", type=int, default=9, help="numbers in [0, max_n]")
    p.add_argument("--max_new", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--inner_steps", type=int, default=1, help="optimizer steps per batch of samples")
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_coef", type=float, default=0.04)
    p.add_argument("--eval_n", type=int, default=None)
    p.add_argument("--eval_G", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    cfg = PRESETS[args.preset]
    steps = args.steps or cfg["steps"]
    prompts = args.prompts or cfg["prompts"]
    G = args.G or cfg["G"]
    lr = args.lr or cfg["lr"]
    eval_n = args.eval_n or cfg["eval_n"]
    name = args.name or f"grpo_{args.preset}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(HERE, "data", "models")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"log_{name}.csv")
    save_path = os.path.join(out_dir, f"{name}.pt")

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    policy, ref, config = load_policy_and_reference(args.sft, device)
    problems = eval_problems(eval_n, args.max_n, seed=0)   # seed 0 = eval; training uses --seed (1)
    print(f"GRPO {args.preset} | {prompts} prompts x G={G} = {prompts * G} samples/step | {steps} steps | "
          f"max_n {args.max_n} | lr {lr:.0e} | kl {args.kl_coef} | clip {args.clip_eps} | "
          f"inner {args.inner_steps} | eval {eval_n} x {args.eval_G} | {log_path}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train(policy, ref, config, steps=steps, prompts_per_step=prompts, G=G, max_n=args.max_n,
          max_new=args.max_new, temperature=args.temperature, top_k=args.top_k, lr=lr,
          warmup_steps=cfg["warmup_steps"], inner_steps=args.inner_steps, clip_eps=args.clip_eps,
          kl_coef=args.kl_coef, eval_problems_list=problems, eval_G=args.eval_G,
          eval_interval=cfg["eval_interval"], log_path=log_path, save_path=save_path, seed=args.seed)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {peak:.2f} GB")
