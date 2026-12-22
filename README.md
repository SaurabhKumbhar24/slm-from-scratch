# SLM From Scratch

Small language models built **from scratch**, end to end: a byte-level BPE tokenizer, a Llama-style transformer,
pretraining on FineWeb-Edu, and every post-training method (SFT, DPO and GRPO), all hand-written in PyTorch. Two sizes
are trained with the same code: **125M** and **250M** parameters.

On top of them sits a research question: **when post-training a small model, does it learn a skill or only a
format?** It is tested on two tasks with held-out test items: 2-digit addition and counting letters in words
("How many r's are in strawberry?"). Each is trained with different output formats: a direct answer, a step-by-step
trace and a calculator call. Every number below is the mean of 3 seeds.

![Held-out addition by method and model size](docs/fig1_addition.png)

## Main results

**Addition.** A step-by-step trace (chain of thought) teaches held-out sums at both sizes. Without steps, the 125M
model fails even after 10 epochs, while the 250M model reaches 93.5% with the same training: the bigger model can
learn the skill without the trace, but the trace learns it far faster and costs no chat quality. GRPO mostly polishes
what SFT taught. Plain GRPO on 1-digit sums learns the trained problems (88-97%) but not addition (under 2% on 2-digit
sums).

| Held-out 2-digit sums, % correct | 125M | 250M |
|---|---|---|
| Direct answer, SFT | 6.0 ± 0.2 | 8.6 ± 0.3 |
| Direct answer, SFT for 10 epochs | 27.1 ± 5.9 | 93.5 ± 0.4 |
| Step-by-step trace, SFT | 85.3 ± 0.6 | 96.3 ± 0.3 |
| Step-by-step trace, SFT + GRPO | 93.3 ± 0.7 | 97.9 ± 0.4 |
| Calculator call, SFT + GRPO | 99.7 ± 0.0 | 100.0 ± 0.0 |
| Plain GRPO on 1-digit sums | 1.4 ± 0.1 | 1.8 ± 0.1 |

**Letter counting.** Words are single tokens, so the model cannot see their letters; it has to spell them first. A
spelling exercise, replaying it while learning to count, and a trace that spells the whole word before counting each
help at both sizes. The trace format decides how much of the stored spelling the model can use. Words never spelled in
training stay near 0%.

![Letter counting, step by step](docs/fig2_letters.png)

**Rewards.** With an answer-only reward, GRPO also pays for lucky answers (right count over a wrong spelling). A
process reward that checks the whole trace beats it in every seed on trained words, at both sizes, but adds little
once SFT is already strong.

## The models

All checkpoints, logs and every evaluation result are on Hugging Face, each with a model card:

| Repo | What |
|---|---|
| [Huggyb/slm-250m](https://huggingface.co/Huggyb/slm-250m) | **start here**: the 250M model (base, SFT, DPO) and all its experiments |
| [Huggyb/slm-125m-base](https://huggingface.co/Huggyb/slm-125m-base) → [sft](https://huggingface.co/Huggyb/slm-125m-sft) → [dpo](https://huggingface.co/Huggyb/slm-125m-dpo) → [grpo](https://huggingface.co/Huggyb/slm-125m-grpo) | the 125M main line |
| [Huggyb/slm-125m-experiments](https://huggingface.co/Huggyb/slm-125m-experiments), [slm-125m-grid](https://huggingface.co/Huggyb/slm-125m-grid) | 125M experiments, seed 1 and seeds 2-3 |
| [Huggyb/fineweb-edu-32k-shards](https://huggingface.co/datasets/Huggyb/fineweb-edu-32k-shards) | 5B tokens of FineWeb-Edu with this tokenizer |
| [Huggyb/slm-posttrain-data](https://huggingface.co/datasets/Huggyb/slm-posttrain-data) | the tokenized task data |

| | 125M | 250M |
|---|---|---|
| Layers / width / heads / KV heads | 16 / 768 / 12 / 4 | 20 / 1,024 / 16 / 4 |
| Parameters | 125,854,464 | 255,108,096 |
| Pretraining tokens | 2.5B | 5.0B |
| Validation bits per byte | 1.004 | 0.917 |
| Pretraining time | 4.6 h on 1x A100 80 GB | 15 h on 1x A100 40 GB |

Both use RMSNorm, RoPE, SwiGLU, grouped-query attention, tied embeddings, a 1,024-token context and a 32,768-token
vocabulary.

![Pretraining curves](docs/fig4_pretraining.png)

### HellaSwag

General knowledge, measured on all 10,042 HellaSwag validation questions: pick the most likely of four endings
(random guessing: 25%). Every model was scored by the same script (`evaluation/hellaswag.py`), using the total
log-probability of each ending divided by its length in characters, so tokenizers don't matter. GPT-2's score matches
its published lm-evaluation-harness result.

| Model | Parameters | Training tokens | HellaSwag (acc_norm) |
|---|---|---|---|
| SmolLM2-135M | 135M | ~2T | 43.7 ± 0.5 |
| **This project, 250M base** | 255M | 5B | **35.4 ± 0.5** |
| GPT-2 | 124M | ~10B | 31.3 ± 0.5 |
| **This project, 125M base** | 126M | 2.5B | **29.8 ± 0.5** |
| This project, 250M after SFT + DPO | 255M | 5B | 34.4 ± 0.5 |
| This project, 250M combined model (+ task SFT + GRPO) | 255M | 5B | 34.3 ± 0.5 |
| This project, 125M after SFT + DPO | 126M | 2.5B | 29.9 ± 0.5 |

The 125M model is close to GPT-2 with a quarter of its training data, and the 250M model passes it. Data matters most at
this size: SmolLM2 saw about 800 times more tokens. Chat post-training (SFT + DPO) costs the 250M model 1.0 point
(paired test on the same questions: z = -3.2), and the 125M model nothing (+0.1). Teaching the combined model its
skills on top of that costs nothing more (-0.1 against the DPO model).

## What is in this repo

| Folder | Contents |
|---|---|
| `tokenizer/` | byte-level BPE: training (incremental pair counts), encoding, decoding; `fineweb_32k.json` |
| `pretraining/` | the model (`attention.py`, `block.py`, `rope.py`, `model.py`), data sharding, the training loop |
| `post-training/01_SFT/` | chat template, loss masking, SFT loop, `chat.py` |
| `post-training/02_DPO/` | sequence log-probs, the DPO loss, the training loop |
| `post-training/03_GRPO/` | group sampling, advantages, clipped policy loss with a KL penalty |
| `post-training/04_CoT/` | addition and letter-counting tasks, traces, rewards, evaluation, GRPO |
| `post-training/05_Tools/` | calculator calls with a tool loop |
| `post-training/06_Combined/` | one model with chat, traces, the calculator and letter counting |
| `evaluation/` | HellaSwag for this project's checkpoints and Hugging Face baselines, with the results |
| `train_all.py` | runs the whole pipeline with one command |

Each stage also has notebooks that build it up step by step.

## Try it

```bash
git clone https://github.com/SaurabhKumbhar24/slm-from-scratch.git
cd slm-from-scratch
pip install -r requirements.txt      # plus PyTorch for your machine
hf download Huggyb/slm-250m checkpoints/m250_combined_grpo_s1.pt --local-dir models
python post-training/01_SFT/chat.py --checkpoint models/checkpoints/m250_combined_grpo_s1.pt
```

Use the trained wording: "What is 49 + 97? Show your steps." or "How many times does the letter r appear in garden?
Show your steps." (`chat.py` has no tool loop: the calculator runs in `post-training/05_Tools/tool_eval.py`.) The model
writes fluent English and makes up facts: it is a small research model, not an assistant.

## Reproduce

```bash
python train_all.py --smoke   # the whole pipeline on a tiny model, 10-20 minutes
python train_all.py           # everything at 250M: under 2 days on one A100 (40 GB GPU memory, 150 GB disk)
```

`train_all.py` downloads and tokenizes the data, checks the pipeline on a tiny model, then pretrains, runs SFT and DPO,
and trains and evaluates every experiment for 3 seeds. If it stops, run the same command again: finished stages are
skipped and training resumes from the last checkpoint. Results land in `data/release/<tag>/`.

## Data and licences

Pretraining: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (ODC-By 1.0). SFT:
[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (Apache-2.0). DPO:
[UltraFeedback binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) (MIT). The task data
is synthetic.

## Next

- Export the 250M combined model to GGUF and run it on an iPhone.
- The paper: *Format or skill? What post-training teaches small LMs trained from scratch.*
