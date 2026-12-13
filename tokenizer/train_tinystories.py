import time
from datasets import load_dataset
from bpe import Tokenizer

if __name__ == "__main__":

    ds = load_dataset("roneneldan/TinyStories", split="validation")
    text = "\n".join(ds["text"])

    tok = Tokenizer()
    t0 = time.time()
    tok.train(text, vocab_size=1025, special_tokens=["<|endoftext|>"])
    print(f"trained {len(tok.merges)} merges in {time.time() - t0:.0f}s, vocab size {tok.vocab_size}")
    tok.save("tinystories_1024.json")