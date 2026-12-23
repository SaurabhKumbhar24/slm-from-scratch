"""Step 11.1: export a checkpoint of this project to Hugging Face Llama format.

The model is already a Llama (RMSNorm, RoPE with HF's rotate_half pairing, SwiGLU, GQA, tied embeddings),
so the export only renames tensors, drops the causal-mask buffers and writes a config.json. llama.cpp's
convert_hf_to_gguf.py can then read the folder (step 11.3).

    cd deployment
    python export_hf.py --checkpoint ../evaluation/data/models/checkpoints/m250_combined_grpo_s1.pt --out data/hf/m250_combined

Writes <out>/config.json, generation_config.json and model.safetensors (fp32), then checks that HF's
LlamaForCausalLM gives the same logits as GPT on random tokens (fp32, CPU). The tokenizer comes in step 11.2.
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "pretraining"))
from model import GPT  # noqa: E402

EOT, IM_START, IM_END = 32765, 32766, 32767


def swiglu_hidden(d_model):
    """Same rule as block.SwiGLU: 8d/3 rounded up to a multiple of 64."""
    h = int(8 * d_model / 3)
    return (h + 63) // 64 * 64


def rename(key):
    """Our state-dict name -> HF Llama name (None = drop)."""
    if key.endswith("attn.mask") or key == "lm_head.weight":   # lm_head = tok_emb (tied), checked in export
        return None
    if key == "tok_emb.weight":
        return "model.embed_tokens.weight"
    if key == "ln_f.weight":
        return "model.norm.weight"
    if key.startswith("blocks."):
        _, i, rest = key.split(".", 2)
        rest = (rest.replace("ln1.", "input_layernorm.")
                    .replace("ln2.", "post_attention_layernorm.")
                    .replace("attn.", "self_attn."))
        return f"model.layers.{i}.{rest}"
    raise KeyError(f"no HF name for {key}")


def hf_config(c, hidden):
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": c["vocab_size"],
        "hidden_size": c["d_model"],
        "intermediate_size": hidden,
        "num_hidden_layers": c["n_layer"],
        "num_attention_heads": c["n_head"],
        "num_key_value_heads": c["n_kv_head"],
        "head_dim": c["d_model"] // c["n_head"],
        "max_position_embeddings": c["context_length"],
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "bos_token_id": EOT,
        "eos_token_id": IM_END,
        "torch_dtype": "float32",
    }


def export(checkpoint, out):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    c, sd = ckpt["config"], ckpt["model"]
    hidden = sd["blocks.0.mlp.gate_proj.weight"].shape[0]
    assert hidden == swiglu_hidden(c["d_model"]), (hidden, swiglu_hidden(c["d_model"]))
    if "lm_head.weight" in sd:
        assert torch.equal(sd["lm_head.weight"], sd["tok_emb.weight"]), "lm_head is not tied to tok_emb"

    tensors = {}
    for k, v in sd.items():
        name = rename(k)
        if name is not None:
            tensors[name] = v.float().contiguous()
    dropped = len(sd) - len(tensors)
    n_params = sum(t.numel() for t in tensors.values())

    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(hf_config(c, hidden), f, indent=2)
    with open(os.path.join(out, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": EOT, "eos_token_id": [IM_END, EOT]}, f, indent=2)
    print(f"wrote {out}: {len(tensors)} tensors ({dropped} dropped: mask buffers + tied lm_head), {n_params:,} params")
    return c, sd


@torch.no_grad()
def verify(c, sd, out, n_seq=2, T=256):
    from transformers import LlamaForCausalLM

    ours = GPT(**c)
    ours.load_state_dict(sd)
    ours.eval()
    hf = LlamaForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    assert hf.lm_head.weight.data_ptr() == hf.model.embed_tokens.weight.data_ptr(), "lm_head is not tied"

    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, c["vocab_size"], (n_seq, T), generator=g)
    x[:, 0] = EOT
    a, _ = ours(x)
    b = hf(x).logits
    diff = (a - b).abs().max().item()
    same_top = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"logits max |diff| {diff:.2e} (logit scale {a.abs().max().item():.1f}), same argmax {100 * same_top:.2f}%")
    assert diff < 1e-3, "HF model does not match: check the mapping or config"
    print("OK: HF LlamaForCausalLM matches GPT")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-verify", dest="verify", action="store_false")
    args = p.parse_args()
    c, sd = export(args.checkpoint, args.out)
    if args.verify:
        verify(c, sd, args.out)
