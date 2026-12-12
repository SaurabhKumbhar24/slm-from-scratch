import torch
import torch.nn.functional as F
from rope import apply_rope, build_rope_cache
import math

class CausalSelfAttention(torch.nn.Module):
    def __init__(self, d_model,context_length, n_head, n_kv_head, use_sdpa, enable_gqa=True, use_rope=True):
        super().__init__()
        self.register_buffer("mask",torch.tril(torch.ones(context_length,context_length)))
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.use_sdpa = use_sdpa
        self.enable_gqa = enable_gqa
        self.use_rope = use_rope
        self.d_model = d_model
        assert d_model % n_head == 0
        self.head_dim = self.d_model // n_head
        if use_rope:
            cos, sin = build_rope_cache(self.head_dim, context_length)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        if enable_gqa:
            assert n_head % n_kv_head == 0
            self.q_proj = torch.nn.Linear(d_model, n_head * self.head_dim, bias=False)
            self.k_proj = torch.nn.Linear(d_model, n_kv_head * self.head_dim, bias=False)
            self.v_proj = torch.nn.Linear(d_model, n_kv_head * self.head_dim, bias=False)
            self.o_proj = torch.nn.Linear(d_model, d_model, bias=False)
        else:
            self.proj = torch.nn.Linear(d_model, d_model)
            self.qkv = torch.nn.Linear(d_model, 3*d_model)
    def forward(self, x):
        B, T, C = x.size()
        if self.enable_gqa:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1,2)
            v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1,2)
        else:
            q,k,v = self.qkv(x).split(C, dim=-1)
            k = k.view(B, T, self.n_head, self.head_dim).transpose(1,2)
            v = v.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        
        
        if self.use_rope:
            q = apply_rope(q, self.cos, self.sin)
            k = apply_rope(k, self.cos, self.sin)

        if self.enable_gqa:
            k = k.repeat_interleave(self.n_head//self.n_kv_head, dim=1)
            v = v.repeat_interleave(self.n_head//self.n_kv_head, dim=1)
        
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        else:
            scores = q @ k.transpose(-2,-1)/ math.sqrt(self.head_dim)
            scores = scores.masked_fill(self.mask[:T,:T]==0, float('-inf'))
            weights = torch.softmax(scores, dim=-1)
            out = weights @ v
        out = out.transpose(1,2).contiguous().view(B,T,C)
        if self.enable_gqa:
            out = self.o_proj(out)
        else:
            out = self.proj(out)
        return out