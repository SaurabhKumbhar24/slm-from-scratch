"""Supervised fine-tuning (SFT) of the pretrained 125M model on smol-smoltalk.

Same loop as pretraining/train.py (bf16 autocast, grad accumulation, clipping, warmup + cosine,
checkpoint/resume, CSV log, fixed-seed samples) with four changes:
  1. start from the pretrained weights (main.pt), not random init
  2. a fresh AdamW (the pretraining m/v state is not loaded)
  3. SFTLoader: whole conversations, right-padded, y = -100 off the assistant tokens
  4. a lower peak LR (1e-4 vs 6e-4)
The loss needs no change: F.cross_entropy in model.py skips targets == -100 by default.

Local smoke test (GTX 1650):  python sft_train.py --preset local
Cloud (A100):                 python sft_train.py --preset cloud --name sft
"""
import argparse
import importlib.util
import math
import os
import sys
import time

import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
PRETRAIN = os.path.join(HERE, "..", "..", "pretraining")
sys.path.append(PRETRAIN)   # after this folder, so the local prepare_data.py wins

# load pretraining/train.py under another name (a plain "import train" could pick up a local train.py)
_spec = importlib.util.spec_from_file_location("pretrain_train", os.path.join(PRETRAIN, "train.py"))
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)
get_lr, configure_optimizer = pt.get_lr, pt.configure_optimizer

from model import GPT                                   #   (pretraining/model.py)
from sft_loader import SFTLoader                        
from prepare_data import format_chat, tok, EOT, IM_START, IM_END   # noqa: E402

PROMPTS = (
    "What is the capital of France?",
    "Give me three tips for studying for an exam.",
    "Explain photosynthesis in simple terms.",
)


def estimate_loss(model, loader, eval_iters):
    """Mean loss over assistant tokens on the same fixed val batches every time."""
    loader.reset()
    device = next(model.parameters()).device
    total = 0.0
    with torch.no_grad():
        for _ in range(eval_iters):
            x, y = loader.get_batch()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(x, y)
            total += loss.item()
    return total / eval_iters


def chat(model, user_message, max_new_tokens=150, seed=0):
    """One-turn chat: ChatML prompt ending in '<|im_start|>assistant\\n', sample until <|im_end|>."""
    device = next(model.parameters()).device
    ids, _ = format_chat([{"role": "user", "content": user_message}])
    ids += [IM_START] + tok.encode_ordinary("assistant\n")
    n_prompt = len(ids)
    idx = torch.tensor([ids], device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(idx[:, -model.context_length:])
            probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=g)
            if next_id.item() in (IM_END, IM_START, EOT):   # end of turn, a new turn, or end of text
                break
            idx = torch.cat([idx, next_id], dim=1)
    return tok.decode(idx[0, n_prompt:].tolist())


def write_samples(model, path, header):
    model.eval()
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"===== {header} =====\n")
        for i, prompt in enumerate(PROMPTS):
            answer = chat(model, prompt, seed=i)
            tqdm.write(f"> {prompt}\n< {answer}")
            f.write(f"USER: {prompt}\nASSISTANT: {answer}\n---\n")
    model.train()


def save_checkpoint(path, raw_model, optimizer, step, config, train_loader, val_loss):
    ckpt = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": config,
        "train_loader": train_loader.get_state(),
        "val_loss": val_loss,
    }
    torch.save(ckpt, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(model, config, train_loader, val_loader, steps, lr, warmup_steps, grad_accum_steps,
          eval_interval, eval_iters, log_path, save_path, use_compile, resume,
          weight_decay=0.1, betas=(0.9, 0.95), peak_flops=312e12):
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    positions_per_step = train_loader.batch_size * train_loader.T * grad_accum_steps  # incl. padding
    samples_path = os.path.splitext(log_path)[0] + "_samples.txt"

    raw_model = model
    if use_compile:
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(**configure_optimizer(model=raw_model, lr=lr, weight_decay=weight_decay,
                                                        betas=betas, fused=device.type == "cuda"))
    min_lr = 0.1 * lr

    start_step = 0
    if resume and os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        train_loader.set_state(ckpt["train_loader"])
        start_step = ckpt["step"] + 1
        with open(log_path) as f:
            lines = f.readlines()
        with open(log_path, "w") as f:
            f.writelines([lines[0]] + [l for l in lines[1:] if int(l.split(",")[0]) < start_step])
        print(f"resumed from {save_path} at step {start_step} (val loss {ckpt['val_loss']:.4f})")
    else:
        with open(log_path, "w") as f:
            f.write("step,train_loss,val_loss,lr,grad_norm,tok_per_s,mfu,epoch\n")
        open(samples_path, "w").close()
        # baseline: the base model before any SFT, for the before/after comparison
        base_val = estimate_loss(raw_model, val_loader, eval_iters)
        print(f"base model (before SFT): val loss {base_val:.4f}")
        write_samples(raw_model, samples_path, f"base model, before SFT | val loss {base_val:.4f}")

    pbar = tqdm(range(start_step, steps), initial=start_step, total=steps)
    for step in pbar:
        t0 = time.time()
        optimizer.zero_grad()
        loss_accum = 0.0
        for _ in range(grad_accum_steps):
            x, y = train_loader.get_batch()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(x, y)              # mean over assistant tokens only (-100 skipped)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        new_lr = get_lr(step=step, max_lr=lr, min_lr=min_lr, warmup_steps=warmup_steps, max_steps=steps)
        for g in optimizer.param_groups:
            g["lr"] = new_lr
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        tok_per_s = positions_per_step / dt
        mfu = 6 * n_params * tok_per_s / peak_flops

        train_loss = loss_accum.item()
        pbar.set_postfix(loss=f"{train_loss:.4f}", norm=f"{norm.item():.3f}", lr=f"{new_lr:.2e}",
                         tok_s=f"{tok_per_s:,.0f}")

        is_eval = step % eval_interval == 0 or step == steps - 1
        val_loss = estimate_loss(model, val_loader, eval_iters) if is_eval else ""

        with open(log_path, "a") as f:
            f.write(f"{step},{train_loss},{val_loss},{new_lr},{norm.item()},{tok_per_s:.0f},{mfu:.4f},"
                    f"{train_loader.epoch}\n")

        if is_eval:
            tqdm.write(f"step {step}: train {train_loss:.4f}, val {val_loss:.4f}, lr {new_lr:.2e}, "
                       f"tok/s {tok_per_s:,.0f}, MFU {mfu:.1%}")
            save_checkpoint(save_path, raw_model, optimizer, step, config, train_loader, val_loss)
            write_samples(raw_model, samples_path, f"step {step} | val loss {val_loss:.4f}")


if __name__ == "__main__":
    PRESETS = {
        # GTX 1650 (4 GB): 125M weights + AdamW state ~2 GB, so short rows and a tiny batch
        "local": dict(T=256, micro_batch=2, accum=1, steps=30, warmup_steps=5, eval_interval=10,
                      eval_iters=5, lr=1e-4, compile=False),
        # A100: 32 x 4 = 128 conversations per step; steps=None means exactly 1 epoch (3,519)
        "cloud": dict(T=1024, micro_batch=32, accum=4, steps=None, warmup_steps=100, eval_interval=250,
                      eval_iters=20, lr=1e-4, compile=True),
    }

    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="local")
    p.add_argument("--name", default=None, help="file name for log/checkpoint (default: sft_<preset>)")
    p.add_argument("--base", default=os.path.join(PRETRAIN, "data", "models_cloud", "main.pt"))
    p.add_argument("--data_dir", default=os.path.join(HERE, "data", "sft"))
    p.add_argument("--T", type=int, default=None, help="row length; examples longer than T are cut (CoT: 128)")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--warmup_steps", type=int, default=None)
    p.add_argument("--eval_interval", type=int, default=None, help="eval + samples + checkpoint every N steps")
    p.add_argument("--eval_iters", type=int, default=None, help="val batches per eval")
    p.add_argument("--micro_batch", type=int, default=None)
    p.add_argument("--accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--seed", type=int, default=0, help="order of the training examples (repeat runs: 1, 2, ...)")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    cfg = PRESETS[args.preset]
    T = args.T or cfg["T"]
    micro_batch = args.micro_batch or cfg["micro_batch"]
    accum = args.accum or cfg["accum"]
    lr = args.lr or cfg["lr"]
    use_compile = cfg["compile"] if args.compile is None else args.compile
    name = args.name or f"sft_{args.preset}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(HERE, "data", "models")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"log_{name}.csv")
    save_path = os.path.join(out_dir, f"{name}.pt")

    train_loader = SFTLoader(args.data_dir, "train", micro_batch, T, device, seed=args.seed)
    val_loader = SFTLoader(args.data_dir, "test", micro_batch, T, device, seed=1234)   # fixed val exam
    steps = args.steps or cfg["steps"] or train_loader.batches_per_epoch() // accum      # 1 epoch

    # 1. start from the pretrained weights (model + config only; not the optimizer)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    config = base["config"]
    assert T <= config["context_length"], f"T={T} > model context {config['context_length']}"
    model = GPT(**config)
    model.load_state_dict(base["model"])
    model.to(device)
    del base

    n_params = sum(q.numel() for q in model.parameters())
    print(f"SFT {args.preset} | base {os.path.basename(args.base)} | {n_params:,} params | "
          f"{micro_batch} x {accum} = {micro_batch * accum} conversations/step, T={T} | {steps:,} steps "
          f"({steps * micro_batch * accum / train_loader.n_conv:.2f} epochs) | lr {lr:.0e} | "
          f"compile {use_compile} | seed {args.seed} | {log_path}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train(model, config, train_loader, val_loader, steps=steps, lr=lr,
          warmup_steps=args.warmup_steps or cfg["warmup_steps"], grad_accum_steps=accum,
          eval_interval=args.eval_interval or cfg["eval_interval"], eval_iters=args.eval_iters or cfg["eval_iters"],
          log_path=log_path, save_path=save_path, use_compile=use_compile, resume=args.resume)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {peak:.2f} GB")
