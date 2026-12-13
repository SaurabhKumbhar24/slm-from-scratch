import time
from datasets import load_dataset
from bpe import Tokenizer
import os

if __name__ == "__main__":

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    tok = Tokenizer()
    t0 = time.time()
    docs = []
    held_docs = []
    size = 0
    HERE = os.path.dirname(os.path.abspath(__file__))
    
    for ex in ds:
        t = ex["text"]
        size += len(t.encode("utf-8"))
        if size <=  100_000_000:
            docs.append(t)
        elif size <= 110_000_000:
            held_docs.append(t)
        else:
            break
    train_text = "\n".join(docs)
    held_text = "\n".join(held_docs)
    
    print(len(docs), "train docs,", len(train_text.encode("utf-8"))//1_000_000, "MB |",
      len(held_docs), "held-out docs,", len(held_text.encode("utf-8"))//1_000_000, "MB")

    with open(os.path.join(HERE, "fineweb_heldout.txt"),"w", encoding="utf-8") as f:
        f.write(held_text)
        
    tok.train(train_text, vocab_size=32768, special_tokens=["<|endoftext|>","<|im_start|>","<|im_end|>"])

    print(f"trained {len(tok.merges)} merges in {time.time() - t0:.0f}s, vocab size {tok.vocab_size}")
    tok.save(os.path.join(HERE, "fineweb_32k.json"))

    