import argparse
import importlib.util
import os
import sys
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows pipes default to cp1252

HERE = os.path.dirname(os.path.abspath(__file__))
PRETRAIN = os.path.join(HERE, "..", "..", "pretraining")
SFT_DIR = os.path.join(HERE, "..", "01_SFT")
sys.path.append(PRETRAIN)

_spec = importlib.util.spec_from_file_location("pretrain_train", os.path.join(PRETRAIN, "train.py"))
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)
get_lr, configure_optimizer = pt.get_lr, pt.configure_optimizer

from model import GPT
from dpo_loader import PairLoader
from prepare_data import sft_prep   # this folder's prepare_data; it holds the SFT format_chat + tokenizer

tok, EOT, IM_START, IM_END = sft_prep.tok, sft_prep.EOT, sft_prep.IM_START, sft_prep.IM_END

PROMPTS = (   # same prompts as SFT, so the samples can be compared side by side
    "What is the capital of France?",
    "Give me three tips for studying for an exam.",
    "Explain photosynthesis in simple terms.",
)


def sequence_logprob(model, x, y):
    logits, _ = model(x)
    logp = F.log_softmax(logits, dim=-1)
    mask = (y != -100)
    y_safe = y.clamp(min=0)
    tok_logp = torch.gather(logp, -1, y_safe.unsqueeze(-1)).squeeze(-1)
    seq_logp = (tok_logp * mask).sum(dim=1)
    # n_tok = mask.sum(dim=1)
    return seq_logp

def dpo_loss(chosen_policy, chosen_ref, rejected_policy, rejected_ref, beta=0.1):
    rc = beta * (chosen_policy - chosen_ref)
    rr = beta * (rejected_policy - rejected_ref)
    z = rc - rr
    loss = -F.logsigmoid(z).mean()
    metrics = {
        "reward_chosen": rc.mean().item(),
        "reward_rejected": rr.mean().item(),
        "margin": z.mean().item(),
        "accuracy": (rc > rr).float().mean().item(),
    }
    return loss, metrics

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

def dpo_forward(policy, ref, xc, yc, xr, yr, beta, device):
    """Stack chosen + rejected into one batch of 2P rows: one forward per model."""
    P = xc.shape[0]
    x = torch.cat([xc, xr])
    y = torch.cat([yc, yr])
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        logp = sequence_logprob(policy, x, y)              
        with torch.no_grad():
            ref_logp = sequence_logprob(ref, x, y)         
    return dpo_loss(chosen_policy=logp[:P], chosen_ref=ref_logp[:P],
                    rejected_policy=logp[P:], rejected_ref=ref_logp[P:], beta=beta)


def evaluate(policy, ref, loader, eval_iters, beta, device):
    """Mean DPO loss and metrics on the same fixed test pairs every time."""
    loader.reset()
    totals = {}
    with torch.no_grad():
        for _ in range(eval_iters):
            loss, m = dpo_forward(policy, ref, *loader.get_batch(), beta=beta, device=device)
            m["loss"] = loss.item()
            for k, v in m.items():
                totals[k] = totals.get(k, 0.0) + v / eval_iters
    return totals

def chat(model, user_message, max_new_tokens=150, seed=0):
    """One-turn chat (same as sft_train.py). Returns (answer text, number of answer tokens)."""
    device = next(model.parameters()).device
    ids, _ = sft_prep.format_chat([{"role": "user", "content": user_message}])
    ids += [IM_START] + tok.encode_ordinary("assistant\n")
    n_prompt = len(ids)
    idx = torch.tensor([ids], device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(idx[:, -model.context_length:])
            probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=g)
            if next_id.item() in (IM_END, IM_START, EOT):
                break
            idx = torch.cat([idx, next_id], dim=1)
    answer = idx[0, n_prompt:].tolist()
    return tok.decode(answer), len(answer)


def write_samples(model, path, header):
    """Answers to PROMPTS + their token lengths (to watch for DPO's length bias)."""
    was_training = model.training
    model.eval()
    lengths = []
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"===== {header} =====\n")
        for i, prompt in enumerate(PROMPTS):
            answer, n = chat(model, prompt, seed=i)
            lengths.append(n)
            tqdm.write(f"> {prompt}\n< [{n} tok] {answer}")
            f.write(f"USER: {prompt}\nASSISTANT [{n} tokens]: {answer}\n---\n")
        f.write(f"mean answer length: {sum(lengths) / len(lengths):.1f} tokens\n\n")
    model.train(was_training)


def save_checkpoint(path, raw_policy, config, step, val):
    """Weights only (no optimizer, no resume: the run is ~13 min). Same keys as sft.pt -> chat.py loads it."""
    ckpt = {"model": raw_policy.state_dict(), "config": config, "step": step, "val": val}
    torch.save(ckpt, path + ".tmp")
    os.replace(path + ".tmp", path)


def fmt_eval(v):
    return (f"val loss {v['loss']:.4f}, acc {v['accuracy']:.3f}, margin {v['margin']:.3f}, "
            f"r_chosen {v['reward_chosen']:.3f}, r_rejected {v['reward_rejected']:.3f}")


def train(policy, ref, config, train_loader, val_loader, steps, lr, warmup_steps, grad_accum_steps, beta,
          eval_interval, eval_iters, log_path, save_path, use_compile):
    device = next(policy.parameters()).device
    positions_per_step = 2 * train_loader.pairs * train_loader.T * grad_accum_steps   # incl. padding
    samples_path = os.path.splitext(log_path)[0] + "_samples.txt"

    raw_policy = policy
    if use_compile:
        policy = torch.compile(policy)
        ref = torch.compile(ref)

    optimizer = torch.optim.AdamW(**configure_optimizer(model=raw_policy, lr=lr, weight_decay=0.0,
                                                        betas=(0.9, 0.95), fused=device.type == "cuda"))
    min_lr = 0.1 * lr

    with open(log_path, "w") as f:
        f.write("step,loss,accuracy,margin,reward_chosen,reward_rejected,"
                "val_loss,val_accuracy,val_margin,lr,grad_norm,tok_per_s,epoch\n")
    open(samples_path, "w").close()

    # baseline: policy == reference, so val loss must be ln 2 = 0.6931 and margin 0
    base = evaluate(policy, ref, val_loader, eval_iters, beta, device)
    print(f"SFT model, before DPO: {fmt_eval(base)}")
    write_samples(raw_policy, samples_path, f"SFT model, before DPO | {fmt_eval(base)}")

    pbar = tqdm(range(steps))
    for step in pbar:
        t0 = time.time()
        optimizer.zero_grad()
        m_accum = {}
        loss_accum = 0.0
        for _ in range(grad_accum_steps):
            loss, m = dpo_forward(policy, ref, *train_loader.get_batch(), beta=beta, device=device)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()
            for k, v in m.items():
                m_accum[k] = m_accum.get(k, 0.0) + v / grad_accum_steps

        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        new_lr = get_lr(step=step, max_lr=lr, min_lr=min_lr, warmup_steps=warmup_steps, max_steps=steps)
        for g in optimizer.param_groups:
            g["lr"] = new_lr
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        tok_per_s = positions_per_step / (time.time() - t0)

        train_loss = loss_accum.item()
        pbar.set_postfix(loss=f"{train_loss:.4f}", acc=f"{m_accum['accuracy']:.2f}",
                         margin=f"{m_accum['margin']:.3f}", norm=f"{norm.item():.3f}", lr=f"{new_lr:.1e}")

        is_eval = step % eval_interval == 0 or step == steps - 1
        v = evaluate(policy, ref, val_loader, eval_iters, beta, device) if is_eval else None

        with open(log_path, "a") as f:
            vals = f"{v['loss']},{v['accuracy']},{v['margin']}" if v else ",,"
            f.write(f"{step},{train_loss},{m_accum['accuracy']},{m_accum['margin']},"
                    f"{m_accum['reward_chosen']},{m_accum['reward_rejected']},{vals},"
                    f"{new_lr},{norm.item()},{tok_per_s:.0f},{train_loader.epoch}\n")
        if v:
            tqdm.write(f"step {step}: train loss {train_loss:.4f} | {fmt_eval(v)}")
            save_checkpoint(save_path, raw_policy, config, step, v)
            write_samples(raw_policy, samples_path, f"step {step} | {fmt_eval(v)}")
    return raw_policy


if __name__ == "__main__":
    PRESETS = {
        # GTX 1650 smoke test: 2 pairs = 4 rows of 256 tokens; lr 1e-5 so it visibly moves
        "local": dict(T=256, pairs=2, accum=1, steps=30, warmup_steps=5, eval_interval=10,
                      eval_iters=5, lr=1e-5, compile=False),
        # A100: 16 x 4 = 64 pairs/step; steps=None -> 1 epoch (47,082 // 16 // 4 = 735)
        "cloud": dict(T=1024, pairs=16, accum=4, steps=None, warmup_steps=50, eval_interval=50,
                      eval_iters=20, lr=1e-6, compile=True),
    }
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="local")
    p.add_argument("--name", default=None, help="file name for log/checkpoint (default: dpo_<preset>)")
    p.add_argument("--sft", default=os.path.join(SFT_DIR, "data", "models", "sft.pt"))
    p.add_argument("--data_dir", default=os.path.join(HERE, "data", "dpo"))
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--pairs", type=int, default=None, help="pairs per micro-batch")
    p.add_argument("--accum", type=int, default=None)
    p.add_argument("--eval_iters", type=int, default=None, help="val batches per eval")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    args = p.parse_args()

    cfg = PRESETS[args.preset]
    pairs = args.pairs or cfg["pairs"]
    accum = args.accum or cfg["accum"]
    lr = args.lr or cfg["lr"]
    use_compile = cfg["compile"] if args.compile is None else args.compile
    name = args.name or f"dpo_{args.preset}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(HERE, "data", "models")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"log_{name}.csv")
    save_path = os.path.join(out_dir, f"{name}.pt")

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    train_loader = PairLoader(args.data_dir, "train", pairs, cfg["T"], device, seed=0)
    val_loader = PairLoader(args.data_dir, "test", pairs, cfg["T"], device, seed=1234)
    steps = args.steps or cfg["steps"] or train_loader.batches_per_epoch() // accum   # 1 epoch

    policy, ref, config = load_policy_and_reference(args.sft, device)
    print(f"DPO {args.preset} | beta {args.beta} | {pairs} x {accum} = {pairs * accum} pairs/step, "
          f"T={cfg['T']} | {steps:,} steps ({steps * pairs * accum / train_loader.n_pairs:.2f} epochs) | "
          f"lr {lr:.0e} | compile {use_compile} | {log_path}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train(policy, ref, config, train_loader, val_loader, steps=steps, lr=lr,
          warmup_steps=cfg["warmup_steps"], grad_accum_steps=accum, beta=args.beta,
          eval_interval=cfg["eval_interval"], eval_iters=args.eval_iters or cfg["eval_iters"], log_path=log_path,
          save_path=save_path, use_compile=use_compile)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {peak:.2f} GB")
