import torch
from attention import CausalSelfAttention

class MLP(torch.nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.l1_layer = torch.nn.Linear(d_model,d_model*4)
        self.gelu = torch.nn.GELU()
        self.l2_layer = torch.nn.Linear(d_model*4,d_model)
    def forward(self,x):
        out = self.l1_layer(x)
        out = self.gelu(out)
        out = self.l2_layer(out)
        return out

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        ms = x.pow(2).mean(dim=-1,keepdim=True)
        x = x*torch.rsqrt(ms + self.eps)
        return x*self.weight

class SwiGLU(torch.nn.Module):
    def __init__(self, d_model):
        super().__init__()
        h = int(8 * d_model//3)
        h = ((h + 63) // 64)*64
        self.gate_proj = torch.nn.Linear(d_model,h, bias=False)
        self.sigmoid = torch.nn.Sigmoid()
        self.up_proj = torch.nn.Linear(d_model,h, bias=False)
        self.down_proj = torch.nn.Linear(h,d_model, bias=False)
    def forward(self,x):
        g = self.gate_proj(x)
        u = self.up_proj(x)
        silu_g = g * self.sigmoid(g)
        out = self.down_proj(silu_g * u)
        return out
    
class Block(torch.nn.Module):
    def __init__(self,
                 d_model,n_head, n_kv_head, context_length, 
                 use_sdpa=True, use_rmsnorm=True, use_rope=True, 
                 enable_gqa=True
                ):
        super().__init__()
        if use_rmsnorm:
            self.ln1 = RMSNorm(d_model)
            self.ln2 = RMSNorm(d_model)
            self.mlp = SwiGLU(d_model=d_model)
        else:
            self.ln1 = torch.nn.LayerNorm(d_model)
            self.ln2 = torch.nn.LayerNorm(d_model)
            self.mlp = MLP(d_model=d_model)
        self.attn = CausalSelfAttention(
            d_model=d_model, 
            context_length=context_length,
            n_head=n_head,
            n_kv_head=n_kv_head,
            use_sdpa=use_sdpa,
            use_rope=use_rope,
            enable_gqa=enable_gqa
        )
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x