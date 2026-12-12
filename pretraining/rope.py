import torch

def build_rope_cache(head_dim, context_length, base=10000):
    inv_freq = 1.0/ base ** (torch.arange(0,head_dim,2)/head_dim)
    pos = torch.arange(context_length)
    ang = torch.outer(pos, inv_freq)
    ang = torch.cat([ang, ang], dim=-1)
    return torch.cos(ang), torch.sin(ang)

def rotate_half(x):
    n = x.shape[-1]//2
    x1 = x[...,:n]
    x2 = x[...,n:]
    return torch.cat([-x2,x1], dim=-1)

def apply_rope(x,cos, sin):
    T = x.shape[-2]
    return x * cos[:T] + rotate_half(x) * sin[:T]
