from tqdm import tqdm
import torch
import math
import os
import time
import sys
import numpy as np
from model import GPT
from loader import ShardLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tokenizer"))
from bpe import Tokenizer 

tok = Tokenizer.load(os.path.join(HERE, "..", "tokenizer", "fineweb_32k.json"))
EOT = tok.special_tokens["<|endoftext|>"]

# def get_batch(data, B, T, device):
#     ix = torch.randint(0, len(data) - T - 1, (B,))
#     x = torch.stack([torch.from_numpy(data[i : i+T].astype(np.int64)) for i in ix])
#     y = torch.stack([torch.from_numpy(data[i+1 : i+T+1].astype(np.int64)) for i in ix])
#     x,y = x.to(device), y.to(device)
#     return x,y

def estimate_loss(model, loader, eval_iters):
    loader.reset()                                 
    device = next(model.parameters()).device
    avg_loss = 0
    with torch.no_grad():
        for step in range(eval_iters):
            x, y = loader.get_batch()     
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16): 
                logits, loss = model(x, y)    
            avg_loss += loss.item() 
    avg_loss = avg_loss/eval_iters
    return avg_loss

def get_lr(step, max_lr, min_lr, warmup_steps, max_steps):
    if step > max_steps:
        return min_lr
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
    return lr

def configure_optimizer(model, lr, weight_decay, betas, fused=True):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0}
    ]
    print(f"decay:    {len(decay)} tensors, {sum(p.numel() for p in decay):,} params")
    print(f"no decay: {len(no_decay)} tensors, {sum(p.numel() for p in no_decay):,} params")

    config = {
        "params": groups,
        "betas": betas,
        "lr":lr,
        "fused":fused
    }
    return config

def save_checkpoint(path, raw_model, optimizer, step, config, train_loader, val_bpb):
    ckpt = {
        "model": raw_model.state_dict(),          
        "optimizer": optimizer.state_dict(),      
        "step": step,                             
        "config": config,                         
        "train_rng": train_loader.get_state(),    
        "val_bpb": val_bpb,                       
    }
    torch.save(ckpt, path + ".tmp")               
    os.replace(path + ".tmp", path)               

def train(
        train_loader, model, steps, 
        B, T, lr, eval_interval, 
        val_loader, config, log_path, 
        save_model_path, weight_decay,
        warmup_steps, grad_accum_steps,
        bytes_per_token,
        use_compile=True,
        betas=(0.9, 0.95), fused=None,
        resume=False,
        peak_flops=312e12,                         # A100 bf16; MFU is meaningless on the GTX 1650
        prompts=("The water cycle is", "The French Revolution began", "Photosynthesis is the process"),
        ):

    if fused is None:
        fused = next(model.parameters()).is_cuda

    n_params = sum(p.numel() for p in model.parameters())
    tokens_per_step = train_loader.batch_size * train_loader.context_length * grad_accum_steps
    samples_path = os.path.splitext(log_path)[0] + "_samples.txt"

    raw_model = model                              
    if use_compile:
        model = torch.compile(model)               

    optimizer = torch.optim.AdamW(**configure_optimizer(model=model, lr=lr, weight_decay=weight_decay, betas=betas, fused=fused))
    device = next(model.parameters()).device

    start_step = 0
    if resume and os.path.exists(save_model_path):
        ckpt = torch.load(save_model_path, map_location=device)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])     
        train_loader.set_state(ckpt["train_rng"])
        start_step = ckpt["step"] + 1                   
        print(f"resumed from {save_model_path} at step {start_step} (val bpb {ckpt['val_bpb']:.4f})")
    else:
        with open(log_path, "w") as f:                   # new run: fresh log with header
            f.write("step,train_loss,val_loss,val_bpb,lr,grad_norm,tok_per_s,mfu\n")
        open(samples_path, "w").close()                  # and an empty samples file

    min_lr = 0.1*lr

    pbar = tqdm(range(start_step, steps), initial=start_step, total=steps)
    for step in pbar:
        t0 = time.time()
        optimizer.zero_grad()
        loss_accum = 0.0
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.get_batch()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits, loss = model(x, y)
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
        tok_per_s = tokens_per_step / dt
        mfu = 6 * n_params * tok_per_s / peak_flops

        train_loss = loss_accum.item()             
        pbar.set_postfix(loss=f"{train_loss:.4f}", norm=f"{norm.item():.3f}", lr=f"{new_lr:.2e}",
                         tok_s=f"{tok_per_s:,.0f}")

        is_eval = step % eval_interval == 0 or step == steps - 1
        val_loss = val_bpb = ""                    
        if is_eval:
            val_loss = estimate_loss(model, val_loader, 20)
            val_bpb = val_loss / math.log(2) / bytes_per_token   

        with open(log_path, "a") as f:            
            f.write(f"{step},{train_loss},{val_loss},{val_bpb},{new_lr},{norm.item()},{tok_per_s:.0f},{mfu:.4f}\n")

        if is_eval:
            tqdm.write(f"Step: {step}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                       f"Val bpb: {val_bpb:.4f}, tok/s: {tok_per_s:,.0f}, MFU: {mfu:.1%}")
            save_checkpoint(save_model_path, raw_model, optimizer, step, config, train_loader, val_bpb)
            with open(samples_path, "a", encoding="utf-8") as f:
                f.write(f"===== step {step} | val bpb {val_bpb:.4f} =====\n")
                for prompt in prompts:
                    text = generate(raw_model, prompt, 100)
                    tqdm.write(f"> {text}")
                    f.write(text + "\n---\n")

def generate(model, prompt, max_new_tokens, seed=42):
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)   
    idx = torch.tensor([[EOT] + tok.encode_ordinary(prompt)], device=device)  
    with torch.no_grad():
        for i in range(max_new_tokens):
            tids = idx[:, -model.context_length:]
            logits, _ = model(tids)
            pred = logits[:, -1, :]
            probs = torch.softmax(pred, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=g)
            idx = torch.cat([idx, next_id], dim=1)
            if next_id.item() == EOT:
                break
        return tok.decode(idx[0, 1:].tolist())      


if __name__ == "__main__":

    B = 8
    T = 256
    lr = 6e-4
    steps = 10_000
    eval_interval = 500
    warmup_steps = 600
    weight_decay = 0.1
    betas = (0.9, 0.95)
    grad_accum_steps = 1
    logs_path = "data/models/log_fw_test.csv"
    model_path = "data/models/fw_test.pt"

    data_dir = "data/fineweb"
    train_loader = ShardLoader(data_dir,"train",B,T,"cuda")
    val_loader = ShardLoader(data_dir,"val",B,T,"cuda", seed=1234)   # fixed seed: same val windows

    token_bytes = np.array([len(tok.vocab[i]) for i in range(tok.vocab_size)])
    token_bytes[list(tok.special_tokens.values())] = 0
    val_shard = np.load(os.path.join(data_dir, "fineweb_0000.npy"), mmap_mode="r")
    bytes_per_token = float(token_bytes[val_shard].mean())
    print(f"val bytes per token: {bytes_per_token:.4f}")

    os.makedirs("data/models",exist_ok=True)
    # train_ds = np.load("data/tinystories_train.npy", mmap_mode="r")
    # val_ds = np.load("data/tinystories_validation.npy", mmap_mode="r")

    torch.manual_seed(0)
    config = dict(
        vocab_size=32768, d_model=256, 
        n_head=4, n_kv_head = 2,
        n_layer=4, context_length=256
    )
    model = GPT(**config)
    print(sum(p.numel() for p in model.parameters()))
    model.to(device="cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.set_float32_matmul_precision("high")
    t0 = time.time()
    
    train(
        train_loader=train_loader, 
        model=model, 
        steps=steps, B=B,T=T,lr=lr,
        eval_interval=eval_interval,
        val_loader=val_loader, 
        config=config,
        log_path=logs_path,
        save_model_path=model_path,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        grad_accum_steps=grad_accum_steps,
        bytes_per_token=bytes_per_token,
        betas=betas,
        use_compile=False,    
        resume=False                    
    )

    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {torch.cuda.max_memory_allocated()/1e9:.2f} GB")