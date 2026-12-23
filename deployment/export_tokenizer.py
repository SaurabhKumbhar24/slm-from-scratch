"""Step 11.2: export this project's byte-level BPE tokenizer (tokenizer/fineweb_32k.json) as a Hugging Face tokenizer.

    cd deployment
    python export_tokenizer.py --out data/hf/m250_combined

Writes tokenizer.json, tokenizer_config.json and special_tokens_map.json next to the model from export_hf.py, then
checks that the HF tokenizer gives exactly the same ids as ours on held-out FineWeb-Edu text, tricky strings
and a ChatML conversation, and that it decodes back to the same text.

How the formats differ:
- Ours stores tokens as raw bytes and merges as id pairs, applied lowest id first.
- HF's byte-level BPE stores tokens as strings, with each byte replaced by a printable stand-in character
  (GPT-2's bytes_to_unicode: byte 32 ' ' -> 'Ġ', byte 10 '\\n' -> 'Ċ', ...), and merges as string pairs in
  rank order. Rank = training order, so "lowest merge id first" becomes "lowest rank first": the same rule.
- The pre-split regex is ours (GPT-2's pattern), used as a Split step before the byte mapping.
"""
import argparse
import json
import os
import sys
import time

from tokenizers import Regex, Tokenizer as HFTokenizer, decoders, models, pre_tokenizers, processors

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.append(os.path.join(ROOT, "tokenizer"))
from bpe import Tokenizer  # noqa: E402

TOKENIZER = os.path.join(ROOT, "tokenizer", "fineweb_32k.json")
HELDOUT = os.path.join(ROOT, "tokenizer", "fineweb_heldout.txt")

# ChatML as used in post-training (01_SFT format_chat). BOS (<|endoftext|>) is added by the tokenizer,
# not by the template, so llama.cpp / PocketPal don't add it twice.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def bytes_to_unicode():
    """GPT-2's map from the 256 byte values to printable unicode characters (same as HF's ByteLevel)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def build_hf(tok):
    b2u = bytes_to_unicode()
    to_str = lambda bts: "".join(b2u[b] for b in bts)  # noqa: E731

    vocab = {}
    for i in range(256 + len(tok.merges)):
        s = to_str(tok.vocab[i])
        assert s not in vocab, f"duplicate token string for id {i}"
        vocab[s] = i
    merges = [(to_str(tok.vocab[a]), to_str(tok.vocab[b])) for (a, b), _ in sorted(tok.merges.items(), key=lambda kv: kv[1])]

    hf = HFTokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False, byte_fallback=False))
    hf.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(tok.pattern), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    hf.decoder = decoders.ByteLevel()
    specials = sorted(tok.special_tokens.items(), key=lambda kv: kv[1])
    hf.add_special_tokens([s for s, _ in specials])
    for s, i in specials:
        assert hf.token_to_id(s) == i, (s, hf.token_to_id(s), i)
    bos = "<|endoftext|>"
    hf.post_processor = processors.TemplateProcessing(
        single=f"{bos} $A", pair=f"{bos} $A {bos} $B", special_tokens=[(bos, tok.special_tokens[bos])])
    return hf


def write_configs(out):
    cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": None,
        "add_bos_token": True,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1024,
        "chat_template": CHAT_TEMPLATE,
    }
    with open(os.path.join(out, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump({k: cfg[k] for k in ("bos_token", "eos_token", "pad_token")}, f, indent=2)


TRICKY = [
    "Hello world", "  leading spaces", "trailing   ", "\n\n\nnew lines\r\n\ttab", "don't we'll they're I'M",
    "1234567890 3.14159 -42 1,000,000", "Héllo wörld 😀 日本語 ½ ﬁ", "â€™ mojibake â€œ", "a" * 300,
    "<|endoftext|> written in text", "x<|im_start|>y<|im_end|>z", "e-mail: name@example.com https://x.org/a?b=1",
    "What is 49 + 97? Show your steps.", "How many times does the letter r appear in garden? Show your steps.",
    "<think>\nones: 9 + 7 = 16, write 6, carry 1\n</think>\nAnswer: 146", "<tool>calc(49+97)</tool>",
]


def verify(tok, hf_dir, max_bytes):
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(hf_dir)

    def same(text, special):
        ours = tok.encode(text) if special else tok.encode_ordinary(text)
        theirs = hf.encode(text, add_special_tokens=False, split_special_tokens=not special)
        return ours == theirs, ours, theirs

    for s in TRICKY:
        for special in (False, True):
            ok, a, b = same(s, special)
            assert ok, f"mismatch on {s!r} (special={special}):\n ours {a}\n hf   {b}"
        assert hf.decode(tok.encode_ordinary(s)) == tok.decode(tok.encode_ordinary(s)), f"decode differs on {s!r}"
    print(f"tricky strings: {len(TRICKY)} x 2 modes identical, decodes identical")

    text = open(HELDOUT, encoding="utf-8").read(max_bytes)
    docs = [d for d in text.split("\n") if d.strip()]
    t0 = time.time()
    n_tok = bad = 0
    for d in docs:
        ok, a, b = same(d, special=False)
        n_tok += len(a)
        if not ok:
            bad += 1
            if bad <= 3:
                k = next(i for i, (x, y) in enumerate(zip(a + [-1], b + [-1])) if x != y)
                print(f"  mismatch at token {k}: ours {a[k:k + 5]} hf {b[k:k + 5]} | {d[:80]!r}")
    print(f"held-out FineWeb-Edu: {len(docs):,} lines, {len(text.encode()):,} bytes, {n_tok:,} tokens, "
          f"{bad} mismatches ({time.time() - t0:.0f} s)")
    assert bad == 0

    msgs = [{"role": "user", "content": "What is 49 + 97? Show your steps."}]
    # Same path as llama.cpp: render the template to text, then tokenize it with BOS added (add_bos_token).
    # (apply_chat_template(tokenize=True) skips BOS, so HF users should tokenize the rendered text like this.)
    prompt = hf.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = hf(prompt, add_special_tokens=True)["input_ids"]
    sp = tok.special_tokens   # same pieces, encoded separately, as in 01_SFT format_chat
    want = [sp["<|endoftext|>"], sp["<|im_start|>"]] + tok.encode_ordinary("user\n") + tok.encode_ordinary(msgs[0]["content"]) \
        + [sp["<|im_end|>"]] + tok.encode_ordinary("\n") + [sp["<|im_start|>"]] + tok.encode_ordinary("assistant\n")
    assert list(ids) == want, f"chat template differs:\n hf   {list(ids)}\n want {want}"
    print(f"chat template: {len(ids)} ids, identical to format_chat's prompt (BOS added once)")
    print("OK: HF tokenizer matches ours")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="the HF model folder from export_hf.py")
    p.add_argument("--max_bytes", type=int, default=20_000_000, help="held-out text to compare (default: all 10 MB)")
    p.add_argument("--no-verify", dest="verify", action="store_false")
    args = p.parse_args()

    tok = Tokenizer.load(TOKENIZER)
    os.makedirs(args.out, exist_ok=True)
    build_hf(tok).save(os.path.join(args.out, "tokenizer.json"))
    write_configs(args.out)
    print(f"wrote {args.out}: tokenizer.json ({tok.vocab_size:,} tokens, {len(tok.merges):,} merges), tokenizer_config.json")
    if args.verify:
        verify(tok, args.out, args.max_bytes)
