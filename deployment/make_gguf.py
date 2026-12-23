"""Step 11.3: convert the Hugging Face folder from export_hf.py + export_tokenizer.py to GGUF, quantize it, and check it.

Needs llama.cpp in deployment/data (gitignored), from release b13638:
    git clone --depth 1 --branch b13638 https://github.com/ggml-org/llama.cpp.git data/llama.cpp     # converter (Python)
    gh release download b13638 -R ggml-org/llama.cpp -p "llama-b13638-bin-win-cpu-x64.zip"         # binaries -> data/llama-bin

    cd deployment
    python make_gguf.py --hf data/hf/m250_combined --name m250_combined

Writes data/gguf/<name>-{f16,q8_0,q4_k_m}.gguf, then for each file:
  - tokenizer: llama.cpp's ids == ours on held-out FineWeb-Edu text and a ChatML prompt,
  - answers: greedy replies to the three trained prompts (addition trace, letter count, chat),
  - perplexity on held-out FineWeb-Edu (same windows for every file, so the quantization cost is the difference;
    f16 = 35.686 on 40 windows, identical to the PyTorch model with llama-perplexity's method),
  - speed on this PC's CPU (llama-bench; the phone is measured in 11.4).
Results go to data/gguf/<name>_checks.json.

The converter identifies a BPE tokenizer by hashing its output on a test string, and ours is unknown to it. Our
pre-split regex is GPT-2's, so we tell it "gpt-2" (llama.cpp then splits text with the same rule); the tokenizer
check below confirms the choice.
llama.cpp's tools turn escape sequences in the input (\\" -> ") into characters by default: always pass --no-escape.
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
LLAMA_CPP = os.path.join(HERE, "data", "llama.cpp")
BIN = os.path.join(HERE, "data", "llama-bin")
HELDOUT = os.path.join(ROOT, "tokenizer", "fineweb_heldout.txt")
sys.path.append(os.path.join(ROOT, "tokenizer"))
from bpe import Tokenizer  # noqa: E402

QUANTS = ["q8_0", "q4_k_m"]
PROMPTS = [
    "What is 49 + 97? Show your steps.",
    "How many times does the letter r appear in garden? Show your steps.",
    "What is the capital of France?",
]


def exe(name):
    return os.path.join(BIN, name + (".exe" if os.name == "nt" else ""))


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed ({r.returncode}):\n{r.stderr[-3000:]}")
    return r


def chat_prompt(question):
    """ChatML without BOS: llama.cpp adds <|endoftext|> itself (add_bos_token)."""
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"


# ---------------------------------------------------------------- convert + quantize

def convert(hf_dir, out):
    """Run llama.cpp's convert_hf_to_gguf.py in this process, with the pre-tokenizer set to gpt-2."""
    sys.path.insert(0, LLAMA_CPP)
    sys.path.insert(1, os.path.join(LLAMA_CPP, "gguf-py"))
    import convert_hf_to_gguf
    from conversion import base

    original = base.TextModel.get_vocab_base_pre

    def gpt2_pre(self, tokenizer):
        try:
            return original(self, tokenizer)
        except NotImplementedError:
            print("pre-tokenizer hash unknown (expected for a new tokenizer): using 'gpt-2'")
            return "gpt-2"

    # The Llama converter tries a SentencePiece tokenizer.model first and falls back to byte-level BPE (the Llama 3
    # path) on FileNotFoundError, but it imports sentencepiece before looking for the file. We have no tokenizer.model.
    original_spm = base.TextModel._set_vocab_sentencepiece

    def no_spm(self, *a, **kw):
        if not (self.dir_model / "tokenizer.model").is_file():
            raise FileNotFoundError("no tokenizer.model: byte-level BPE")
        return original_spm(self, *a, **kw)

    base.TextModel.get_vocab_base_pre = gpt2_pre
    base.TextModel._set_vocab_sentencepiece = no_spm
    argv = sys.argv
    sys.argv = ["convert_hf_to_gguf.py", hf_dir, "--outtype", "f16", "--outfile", out]
    try:
        convert_hf_to_gguf.main()
    finally:
        sys.argv = argv
        base.TextModel.get_vocab_base_pre = original
        base.TextModel._set_vocab_sentencepiece = original_spm


def quantize(src, dst, qtype):
    r = run([exe("llama-quantize"), src, dst, qtype.upper()])
    fallbacks = sorted(set(re.findall(r"falling back to (\w+)", r.stdout + r.stderr)))
    return fallbacks


# ---------------------------------------------------------------- checks

def check_tokenizer(gguf, tok, n_bytes=300_000):
    """llama-tokenize vs our Tokenizer, on held-out text (plain) and a chat prompt (special tokens parsed)."""
    text = open(HELDOUT, encoding="utf-8").read(n_bytes)
    text = text[: text.rfind("\n")]           # whole lines
    tmp = os.path.join(HERE, "data", "gguf", "_tok_check.txt")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    r = run([exe("llama-tokenize"), "-m", gguf, "-f", tmp, "--ids", "--no-bos", "--no-parse-special", "--no-escape", "--log-disable"])
    os.remove(tmp)
    theirs = ast.literal_eval(r.stdout.strip().splitlines()[-1])
    ours = tok.encode_ordinary(text)
    first_diff = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), None)
    if first_diff is None and len(ours) != len(theirs):
        first_diff = min(len(ours), len(theirs))

    prompt = chat_prompt(PROMPTS[0])
    r = run([exe("llama-tokenize"), "-m", gguf, "-p", prompt, "--ids", "--no-escape", "--log-disable"])
    chat_theirs = ast.literal_eval(r.stdout.strip().splitlines()[-1])
    chat_ours = [tok.special_tokens["<|endoftext|>"]] + tok.encode(prompt)
    return {"heldout_tokens": len(ours), "heldout_identical": first_diff is None, "first_diff": first_diff,
            "chat_identical": chat_ours == chat_theirs}


def check_answers(gguf):
    out = []
    for q in PROMPTS:
        r = run([exe("llama-completion"), "-m", gguf, "-p", chat_prompt(q), "-n", "150", "--temp", "0",
                 "-no-cnv", "--no-display-prompt", "--no-escape", "-s", "0"])   # --log-disable would hide the reply
        answer = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout).replace("[end of text]", "").strip()
        out.append({"prompt": q, "answer": answer})
    return out


def check_perplexity(gguf, chunks):
    r = run([exe("llama-perplexity"), "-m", gguf, "-f", HELDOUT, "-c", "1024", "--chunks", str(chunks), "-b", "1024", "--no-escape"])
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", r.stdout + r.stderr)
    return {"ppl": float(m.group(1)), "ppl_err": float(m.group(2)), "chunks": chunks, "ctx": 1024}


def check_speed(gguf):
    r = run([exe("llama-bench"), "-m", gguf, "-p", "128", "-n", "64", "-r", "2", "-o", "json"])
    rows = json.loads(r.stdout)
    return {("prompt_tok_s" if row["n_prompt"] else "gen_tok_s"): round(row["avg_ts"], 1) for row in rows}


def answer_ok(i, text):
    """146 for the sum, 1 for the r's in garden, Paris for the chat question."""
    final = re.findall(r"Answer: (\d+)", text)
    return [final[-1:] == ["146"], final[-1:] == ["1"], "Paris" in text][i]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hf", required=True, help="HF folder from export_hf.py + export_tokenizer.py")
    p.add_argument("--name", required=True)
    p.add_argument("--chunks", type=int, default=40, help="perplexity windows of 1,024 tokens")
    p.add_argument("--skip-convert", action="store_true", help="reuse existing GGUF files, only run the checks")
    args = p.parse_args()

    out_dir = os.path.join(HERE, "data", "gguf")
    os.makedirs(out_dir, exist_ok=True)
    files = {q: os.path.join(out_dir, f"{args.name}-{q}.gguf") for q in ["f16"] + QUANTS}
    results = {"llama_cpp": "b13638", "files": {}}

    if not args.skip_convert:
        t0 = time.time()
        convert(args.hf, files["f16"])
        print(f"f16: {os.path.getsize(files['f16']) / 1e6:.0f} MB ({time.time() - t0:.0f} s)")
        for q in QUANTS:
            fb = quantize(files["f16"], files[q], q)
            results.setdefault("fallbacks", {})[q] = fb
            print(f"{q}: {os.path.getsize(files[q]) / 1e6:.0f} MB" + (f" (some tensors fell back to {', '.join(fb)})" if fb else ""))

    tok = Tokenizer.load(os.path.join(ROOT, "tokenizer", "fineweb_32k.json"))
    for q, path in files.items():
        t0 = time.time()
        r = {"mb": round(os.path.getsize(path) / 1e6, 1)}
        r["tokenizer"] = check_tokenizer(path, tok)
        r["answers"] = check_answers(path)
        r["answers_ok"] = [answer_ok(i, a["answer"]) for i, a in enumerate(r["answers"])]
        r.update(check_perplexity(path, args.chunks))
        r.update(check_speed(path))
        results["files"][q] = r
        t = r["tokenizer"]
        print(f"\n== {q}: {r['mb']:.0f} MB | tokenizer held-out {'identical' if t['heldout_identical'] else 'DIFFERS at ' + str(t['first_diff'])}"
              f" ({t['heldout_tokens']:,} tokens), chat {'identical' if t['chat_identical'] else 'DIFFERS'}"
              f" | PPL {r['ppl']:.3f} ± {r['ppl_err']:.3f} | CPU {r.get('prompt_tok_s')} prompt / {r.get('gen_tok_s')} gen tok/s"
              f" | answers ok {sum(r['answers_ok'])}/3 ({time.time() - t0:.0f} s)")
        for a in r["answers"]:
            print(f"  Q: {a['prompt']}\n  A: {a['answer']!r}")

    base_ppl = results["files"]["f16"]["ppl"]
    for q in QUANTS:
        print(f"{q}: perplexity {100 * (results['files'][q]['ppl'] / base_ppl - 1):+.2f}% vs f16")
    with open(os.path.join(out_dir, f"{args.name}_checks.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"wrote {out_dir}/{args.name}_checks.json")
