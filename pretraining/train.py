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
from bpe import Tokenizer  # noqa: E402

tok = Tokenizer.load(os.path.join(HERE, "..", "tokenizer", "fineweb_32k.json"))
EOT = tok.special_tokens["<|endoftext|>"]

# def get_batch(data, B, T, device):
#     ix = torch.randint(0, len(data) - T - 1, (B,))
#     x = torch.stack([torch.from_numpy(data[i : i+T].astype(np.int64)) for i in ix])
#     y = torch.stack([torch.from_numpy(data[i+1 : i+T+1].astype(np.int64)) for i in ix])
#     x,y = x.to(device), y.to(device)
#     return x,y

def estimate_loss(model, loader, eval_iters):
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


def train(
        train_loader, model, steps, 
        B, T, lr, eval_interval, 
        val_loader, config, log_path, 
        save_model_path, weight_decay,
        warmup_steps, grad_accum_steps, 
        use_compile=True,
        betas=(0.9, 0.95), fused=None
        ):

    if fused is None:                              
        fused = next(model.parameters()).is_cuda

    raw_model = model                              
    if use_compile:
        model = torch.compile(model)               

    optimizer = torch.optim.AdamW(**configure_optimizer(model=model, lr=lr, weight_decay=weight_decay, betas=betas, fused=fused))
    device = next(model.parameters()).device

    with open(log_path, "w") as f:
        f.write("step,train_loss,val_loss,lr,grad_norm\n")

    min_lr = 0.1*lr

    pbar = tqdm(range(steps))
    for step in pbar:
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

        pbar.set_postfix(loss=f"{loss_accum.item():.4f}", norm=f"{norm.item():.3f}", lr=f"{new_lr:.2e}")

        if step % eval_interval == 0 or step == steps - 1:
            val_loss = estimate_loss(model,val_loader, 20)
            train_loss = loss_accum.item()         # this step's loss, on batches not trained on before
            with open(log_path, "a") as f:
                f.write(f"{step},{train_loss},{val_loss},{new_lr},{norm.item()}\n")
            tqdm.write(f"Step: {step}, Train Loss: {train_loss}, Val Loss: {val_loss}")
            torch.save({
                "model":raw_model.state_dict(),
                "config":config, "step": step, 
                "val_loss":val_loss
                },
                save_model_path
            )
            tqdm.write(generate(raw_model,"The water cycle is", 100))

def generate(model, prompt, max_new_tokens):
    device = next(model.parameters()).device
    idx = torch.tensor([[EOT] + tok.encode_ordinary(prompt)], device=device)   # (1, n)
    with torch.no_grad():
        for i in range(max_new_tokens):
            tids = idx[:, -model.context_length:]
            logits, _ = model(tids)
            pred = logits[:, -1, :]
            probs = torch.softmax(pred, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if next_id.item() == EOT:
                break
        return tok.decode(idx[0, 1:].tolist())      # row 0, skip the leading EOT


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
    val_loader = ShardLoader(data_dir,"val",B,T,"cuda")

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
        betas=betas,
        use_compile=False,                        
    )

    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"{torch.cuda.max_memory_allocated()/1e9} (GB) {steps*B*T/dt} (tokens/s)")