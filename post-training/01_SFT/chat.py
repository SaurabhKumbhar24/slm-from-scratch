"""Interactive multi-turn chat with the SFT model (or the base model, for comparison).

    python chat.py                                   # sft.pt, temperature 0.7, top-k 50
    python chat.py --temperature 0.2                 # cautious
    python chat.py --checkpoint ../../pretraining/data/models_cloud/main.pt   # base model
    python chat.py --system "Answer in one sentence."

Commands: /reset clears the history, /quit exits.
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "..", "pretraining"))   # after this folder: local prepare_data wins
from model import GPT                                            # noqa: E402
from prepare_data import format_chat, tok, EOT, IM_START, IM_END  # noqa: E402

STOP_IDS = (IM_END, IM_START, EOT)
ASSISTANT_HEADER = [IM_START] + tok.encode_ordinary("assistant\n")


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def build_prompt(messages, max_prompt_len):
    """ChatML prompt ending in '<|im_start|>assistant\\n'. Drops the oldest user/assistant pair
    (never a system message, never half a turn) until it fits."""
    messages = list(messages)
    while True:
        ids = format_chat(messages)[0] + ASSISTANT_HEADER
        non_system = [i for i, m in enumerate(messages) if m["role"] != "system"]
        if len(ids) <= max_prompt_len or len(non_system) <= 1:
            return ids[-max_prompt_len:], messages    # a single huge message: keep its end
        del messages[non_system[0]:non_system[0] + 2]  # oldest user + its assistant reply


def sample_next(logits, temperature, top_k, generator):
    """logits: (vocab,) for the last position -> one token id."""
    if temperature <= 0:                                  # greedy
        return int(torch.argmax(logits))
    logits = logits / temperature                         # <1 sharper, >1 flatter
    if top_k and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k).values[-1]        # k-th largest logit
        logits = logits.masked_fill(logits < kth, float("-inf"))   # everything else gets prob 0
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator))


@torch.no_grad()
def generate_reply(model, messages, temperature=0.7, top_k=50, max_new_tokens=300,
                   generator=None, stream=True):
    device = next(model.parameters()).device
    ctx = model.context_length
    prompt, used = build_prompt(messages, ctx - max_new_tokens)
    if len(used) < len(messages) and stream:
        print(f"[context full: dropped the {(len(messages) - len(used)) // 2} oldest turn(s)]")

    idx = torch.tensor([prompt], device=device)
    new, printed = [], ""
    for _ in range(max_new_tokens):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(idx[:, -ctx:])
        next_id = sample_next(logits[0, -1].float(), temperature, top_k, generator)
        if next_id in STOP_IDS:
            break
        new.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)
        if stream:                                        # print as it goes; wait out half UTF-8 chars
            text = tok.decode(new)
            if not text.endswith("�"):
                print(text[len(printed):], end="", flush=True)
                printed = text
    else:
        if stream:
            print(" [max_new_tokens reached]", end="")
    if stream:
        print()
    return tok.decode(new)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join(HERE, "data", "models", "sft.pt"))
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_new_tokens", type=int, default=300)
    p.add_argument("--system", default=None, help="optional system message")
    p.add_argument("--seed", type=int, default=None, help="fixed seed = repeatable answers")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    generator = torch.Generator(device=device)
    if args.seed is not None:
        generator.manual_seed(args.seed)
    else:
        generator.seed()

    start = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(start)
    print(f"{os.path.basename(args.checkpoint)} on {device} | temperature {args.temperature}, "
          f"top-k {args.top_k} | /reset, /quit")

    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            messages = list(start)
            print("[history cleared]")
            continue
        messages.append({"role": "user", "content": user})
        print("bot> ", end="", flush=True)
        reply = generate_reply(model, messages, args.temperature, args.top_k, args.max_new_tokens, generator)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
