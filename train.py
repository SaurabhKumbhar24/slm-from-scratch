from tqdm import tqdm
import torch
import os
import time
import tiktoken
import numpy as np
from model import GPT

enc = tiktoken.get_encoding("gpt2")

def get_batch(data, B, T, device):
    ix = torch.randint(0, len(data) - T - 1, (B,))
    x = torch.stack([torch.from_numpy(data[i : i+T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i+1 : i+T+1].astype(np.int64)) for i in ix])
    x,y = x.to(device), y.to(device)
    return x,y

def estimate_loss(model, B, T, data):
    device = next(model.parameters()).device
    avg_loss = 0
    with torch.no_grad():
        for step in range(20):
            x, y = get_batch(data, B, T, device)      
            logits, loss = model(x, y)    
            avg_loss += loss.item() 
    avg_loss = avg_loss/20
    return avg_loss

def train(data, model, steps, B, T, lr, eval_interval, val_data, config, log_path, save_model_path):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    device = next(model.parameters()).device

    with open(log_path, "w") as f:
        f.write("step,train_loss,val_loss\n")

    for step in tqdm(range(steps)):
        x, y = get_batch(data, B, T, device=device)      
        logits, loss = model(x, y)    
        optimizer.zero_grad()         
        loss.backward()               
        optimizer.step()
        if step % eval_interval == 0 or step == steps - 1:
            val_loss = estimate_loss(model,B,T,val_data)
            train_loss = estimate_loss(model,B,T,data)
            with open(log_path, "a") as f:
                f.write(f"{step},{train_loss},{val_loss}\n")
            tqdm.write(f"Step: {step}, Train Loss: {train_loss}, Val Loss: {val_loss}")
            torch.save({
                "model":model.state_dict(), 
                "config":config, "step": step, 
                "val_loss":val_loss
                },
                save_model_path
            )
            tqdm.write(generate(model,"Once upon a time", 100))

def generate(model, prompt, max_new_tokens):
    device = next(model.parameters()).device
    idx = torch.tensor([enc.encode(prompt)], device=device)
    with torch.no_grad():
        for i in range(max_new_tokens):
            tids = idx[:, -model.context_length:]
            logits, _ = model(tids)
            pred = logits[:, -1, :]
            probs = torch.softmax(pred, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if next_id.item() == enc.eot_token:
                break
        return enc.decode(idx[0].tolist())


if __name__ == "__main__":

    B = 8
    T = 256
    lr = 1e-3
    steps = 10_000

    os.makedirs("data/models",exist_ok=True)
    train_ds = np.load("data/tinystories_train.npy", mmap_mode="r")
    val_ds = np.load("data/tinystories_validation.npy", mmap_mode="r")

    torch.manual_seed(0)
    config = dict(
        vocab_size=50257, d_model=256, 
        n_head=4, n_kv_head = 2,
        n_layer=6, context_length=256
    )
    model = GPT(**config)
    print(sum(p.numel() for p in model.parameters()))
    model.to(device="cuda")
    
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    
    train(
        train_ds, 
        model, 
        steps=steps, B=B,T=T,lr=lr,
        eval_interval=500,
        val_data=val_ds, 
        config=config,
        log_path="data/models/log_v2.csv",
        save_model_path="data/models/tinystories_v2.pt"
    )

    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"{torch.cuda.max_memory_allocated()/1e9} (GB) {steps*B*T/dt} (tokens/s)")