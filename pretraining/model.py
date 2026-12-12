import torch
import torch.nn.functional as F
from block import Block, RMSNorm

class GPT(torch.nn.Module):

    def _init_weights(self, module):
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        if isinstance(module, torch.nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def __init__(self, 
                 vocab_size, d_model, n_head, 
                 n_kv_head, n_layer, context_length, 
                 use_sdpa=True, use_rope=True, use_rmsnorm=True,
                 enable_gqa=True
                ):
        super().__init__()
        self.context_length = context_length
        self.tok_emb = torch.nn.Embedding(vocab_size, d_model)
        self.use_rope = use_rope
        self.n_kv_head = n_kv_head
        if not use_rope:
            self.pos_emb = torch.nn.Embedding(context_length, d_model)
            self.ln_f = torch.nn.Linear(d_model, d_model)
        else:
            self.ln_f = RMSNorm(d_model)
        self.blocks = torch.nn.ModuleList([Block(
            d_model, n_head, n_kv_head=n_kv_head, 
            context_length=context_length, use_sdpa=use_sdpa, 
            use_rmsnorm=use_rmsnorm, use_rope=use_rope, enable_gqa=enable_gqa
            ) for _ in range(n_layer)])
        self.lm_head = torch.nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        
    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.context_length
        tok = self.tok_emb(idx)
        if self.use_rope:
            x = tok
        else:
            pos = self.pos_emb(torch.arange(T, device=idx.device))
            x = tok + pos
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1,logits.size(-1)),targets.view(-1))
        else:
            loss = None
            
        return logits, loss