"""Train everything for one model size with one command: data, pretraining, SFT, DPO, and every branch of the paper.

    python train_all.py                      # the ~255M model, 3 seeds
    python train_all.py --list               # print the stages and what is already done
    python train_all.py --smoke              # the whole pipeline on a tiny model, a few steps per stage

Run the same command again after a crash or a stopped machine: finished stages are skipped, and pretraining and SFT
resume from their last checkpoint. If one branch fails, the stages that need it are skipped and the others still run.

Stages
  data       shards 0000-0024 from Hugging Face, 0025-0049 tokenized here; SFT, DPO and task data
  check      --smoke, so a bug shows up before the long pretraining run and not after it
  main       pretraining (5.0B tokens) -> sft -> dpo
  per seed   addition: CoT, direct (1 and 10 epochs), tools; letters: spelling, replay, spell first, direct controls;
             GRPO on each branch; the combined chat + CoT + tools + letters model (9b)
Every model is evaluated right after it is trained. Output: data/release/<tag>/ with weights-only checkpoints, logs,
samples, results and summary.csv, ready for one upload:
    hf upload <user>/<repo> data/release/<tag> . --private

The post-training grid can also run on an existing DPO checkpoint (same stages, so both sizes can be compared):
    python train_all.py --tag m125 --dpo post-training/02_DPO/data/models/dpo.pt

--only <regex> runs just the stages whose names match, plus what they need (needs --dpo). The filler-token control:
    python train_all.py --tag m250 --dpo <m250_dpo.pt> --only filler
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.abspath(__file__))
PRE, POST = os.path.join(ROOT, "pretraining"), os.path.join(ROOT, "post-training")
SFT, DPO, GRPO, COT, TOOLS, COMB = (os.path.join(POST, d) for d in (
    "01_SFT", "02_DPO", "03_GRPO", "04_CoT", "05_Tools", "06_Combined"))
MODEL_DIRS = [os.path.join(d, "data", "models") for d in (PRE, SFT, DPO, GRPO, COT, TOOLS, COMB)]
SHARDS = os.path.join(PRE, "data", "fineweb")
N_SHARDS, SHARD_BYTES = 50, 200_000_128
OLD_SHARDS, OLD_DOCS = 25, 2_406_782                      # shards 0000-0024 used the first 2,406,782 documents
SMOKE_TAG = "pipesmoke"


@dataclass
class Stage:
    name: str
    cmd: list                                             # arguments after `python`
    cwd: str
    deps: list = field(default_factory=list)
    files: list = field(default_factory=list)             # data stages: already done if all of these exist
    strip: str = None                                     # SFT checkpoint: drop the optimizer state when finished
    tries: int = 2


def model_path(folder, name):
    return os.path.join(folder, "data", "models", f"{name}.pt")


def npy(folder, *splits):
    return [os.path.join(folder, f"{s}_{k}.npy") for s in splits for k in ("tokens", "mask", "offsets")]


def task_dir(name):
    return os.path.join(COT, "data", name)


# ------------------------------------------------------------------ stages

def data_stages(workers):
    py_download = ("from huggingface_hub import snapshot_download as d; d('Huggyb/fineweb-edu-32k-shards', "
                   f"repo_type='dataset', allow_patterns='*.npy', local_dir={SHARDS!r})")
    shard = [os.path.join(SHARDS, f"fineweb_{i:04d}.npy") for i in range(N_SHARDS)]
    sft_data, dpo_data = os.path.join(SFT, "data", "sft"), os.path.join(DPO, "data", "dpo")
    tools, combined = os.path.join(TOOLS, "data", "tools"), os.path.join(COMB, "data", "combined")
    st = [
        Stage("data_shards_download", ["-c", py_download], PRE, files=shard[:OLD_SHARDS], tries=5),
        Stage("data_shards_tokenize", ["prepare_fineweb.py", "--skip_docs", OLD_DOCS, "--first_shard", OLD_SHARDS,
              "--max_tokens", (N_SHARDS - OLD_SHARDS) * 100_000_000, "--workers", workers], PRE,
              files=shard[OLD_SHARDS:], tries=3),
    ]
    return st + post_data_stages(sft_data, dpo_data, tools, combined)


def post_data_stages(sft_data, dpo_data, tools, combined):
    st = [
        Stage("data_sft", ["prepare_data.py"], SFT, files=npy(sft_data, "train", "test")),
        Stage("data_dpo", ["prepare_data.py"], DPO,
              files=npy(dpo_data, "train_chosen", "train_rejected", "test_chosen", "test_rejected")),
        Stage("data_tools", ["prepare_tools.py"], TOOLS, ["data_sft"], npy(tools, "train", "test", "tool_test", "chat_test")),
        Stage("data_combined", ["prepare_combined.py"], COMB, ["data_sft"], npy(combined, "train", "test", "chat_test")),
    ]
    for task, replay in (("cot", 0), ("direct", 0), ("filler", 0), ("letters", 0), ("spell", 0), ("letters", 1),
                         ("letters_direct", 1), ("letters_spellfirst", 1)):
        name = task + ("_replay_spell" if replay else "")
        st.append(Stage(f"data_{name}", ["prepare_cot.py", "--task", task] + (["--replay", "spell"] if replay else []),
                        COT, ["data_sft"], npy(task_dir(name), "train", "test", f"{task}_test", "chat_test")))
    return st


def main_stages(tag, smoke):
    """Pretraining -> SFT -> DPO. The micro-batches are half of the 125M run's (40 GB card), with twice the accumulation
    and twice the eval batches: same tokens per step and the same validation examples."""
    main, sft, dpo = f"{tag}_main", f"{tag}_sft", f"{tag}_dpo"
    if smoke:
        pre = ["--preset", "smoke"]
        s = ["--micro_batch", 2, "--accum", 1, "--steps", 2, "--eval_iters", 1, "--no-compile"]
        d = ["--pairs", 1, "--accum", 1, "--steps", 2, "--eval_iters", 1, "--no-compile"]
    else:
        pre = ["--preset", "250m"]
        s = ["--micro_batch", 16, "--accum", 8, "--eval_iters", 40]
        d = ["--pairs", 8, "--accum", 8, "--eval_iters", 40]
    return [
        Stage("pretrain", ["train.py", *pre, "--name", main, "--resume"], PRE, tries=5),
        Stage("sft", ["sft_train.py", "--preset", "cloud", "--base", model_path(PRE, main), "--name", sft, "--resume", *s],
              SFT, ["pretrain"], strip=model_path(SFT, sft), tries=3),
        Stage("dpo", ["dpo_train.py", "--preset", "cloud", "--sft", model_path(SFT, sft), "--name", dpo, *d],
              DPO, ["sft"]),
    ]


class Grid:
    """The post-training branches of one seed. Seed 1 uses the data order of the first 125M runs (--seed 0)."""

    def __init__(self, tag, dpo, smoke, dpo_stage):
        self.tag, self.dpo, self.smoke, self.dpo_stage = tag, dpo, smoke, dpo_stage
        self.stages = []

    def name(self, model, seed):
        return f"{self.tag}_{model}_s{seed}"

    def sft(self, model, seed, data, base=None, steps=None, long=False):
        name = self.name(model, seed)
        cmd = ["sft_train.py", "--preset", "cloud", "--name", name, "--data_dir", data,
               "--base", model_path(SFT, self.name(base, seed)) if base else self.dpo,
               "--T", 256, "--accum", 1, "--lr", "2e-5", "--warmup_steps", 20, "--seed", seed - 1, "--resume"]
        if self.smoke:
            cmd += ["--micro_batch", 2, "--steps", 2, "--eval_iters", 1, "--no-compile"]
        else:
            cmd += ["--micro_batch", 32, "--eval_interval", 1000 if long else 300] + (["--steps", steps] if steps else [])
        deps = [self.name(base, seed)] if base else self.dpo_stage
        self.stages.append(Stage(name, cmd, SFT, list(deps), strip=model_path(SFT, name), tries=3))

    def grpo(self, model, seed, start, folder, script, flags=()):
        name = self.name(model, seed)
        cmd = [script, "--preset", "cloud", "--name", name, "--seed", seed, *flags,
               "--sft", model_path(SFT, self.name(start, seed)) if start else self.dpo]
        if self.smoke:
            cmd += ["--steps", 1, "--prompts", 3, "--G", 2, "--eval_n", 3, "--eval_G", 1]
        self.stages.append(Stage(name, cmd, folder, [self.name(start, seed)] if start else list(self.dpo_stage)))

    def evaluate(self, model, seed, folder, *tests):
        """One eval per test. Test names: see TESTS."""
        name = self.name(model, seed) if model else f"{self.tag}_dpo"
        ckpt = model_path(folder, name) if model else self.dpo
        for test in tests:
            task, data, flag = TESTS[test]
            if task == "tools":
                cmd, cwd = ["tool_eval.py", "--data_dir", data], TOOLS
            else:
                cmd, cwd = ["cot_eval.py", "--task", task, "--data_dir", data] + ([flag] if flag else []), COT
            cmd += ["--checkpoint", ckpt, "--name", f"{name}__{test}"]
            cmd += ["--G", 2, "--n_pairs", 2] if self.smoke else ["--G", 16]
            self.stages.append(Stage(f"eval_{name}__{test}", cmd, cwd, [name] if model else list(self.dpo_stage)))

    def baseline(self):
        self.evaluate(None, 0, DPO, "cot", "direct", "tools", "letters")

    def seed(self, s):
        spelled = ("spellfirst_spelled", "spellfirst_seen", "spell_seen")
        direct = ("letters_direct_spelled", "letters_direct_seen", "letters_direct")

        # addition
        self.sft("cot_sft", s, task_dir("cot"))
        self.evaluate("cot_sft", s, SFT, "cot")
        self.sft("direct_sft", s, task_dir("direct"))
        self.evaluate("direct_sft", s, SFT, "direct")
        self.sft("tool_sft", s, os.path.join(TOOLS, "data", "tools"))
        self.evaluate("tool_sft", s, SFT, "tools")

        # letters: no spelling / spelling, forgotten / spelling + replay / + spell-first trace
        self.sft("letters_sft", s, task_dir("letters"))
        self.evaluate("letters_sft", s, SFT, "letters_seen", "letters")
        self.sft("spell_sft", s, task_dir("spell"), long=True)
        self.evaluate("spell_sft", s, SFT, "spell_seen", "spell")
        self.sft("spell_letters_sft", s, task_dir("letters"), base="spell_sft")
        self.evaluate("spell_letters_sft", s, SFT, "letters_spelled", "letters_seen", "spell_seen")
        self.sft("replay_letters_sft", s, task_dir("letters_replay_spell"), base="spell_sft")
        self.evaluate("replay_letters_sft", s, SFT, "letters_spelled", "letters_seen", "spell_seen")
        self.sft("spellfirst_sft", s, task_dir("letters_spellfirst_replay_spell"), base="spell_sft")
        self.evaluate("spellfirst_sft", s, SFT, *spelled, "spellfirst")
        self.sft("replay_direct_sft", s, task_dir("letters_direct_replay_spell"), base="spell_sft")
        self.evaluate("replay_direct_sft", s, SFT, *direct)

        # GRPO
        self.grpo("plain_grpo", s, None, GRPO, "grpo_train.py")
        self.evaluate("plain_grpo", s, GRPO, "direct")
        self.grpo("cot_grpo", s, "cot_sft", COT, "cot_grpo.py", ["--task", "cot"])
        self.evaluate("cot_grpo", s, COT, "cot")
        self.grpo("direct_grpo", s, "direct_sft", COT, "cot_grpo.py", ["--task", "direct"])
        self.evaluate("direct_grpo", s, COT, "direct")
        self.grpo("tool_grpo", s, "tool_sft", TOOLS, "tool_grpo.py")
        self.evaluate("tool_grpo", s, TOOLS, "tools")
        for reward in ("process", "answer"):
            self.grpo(f"spellfirst_grpo_{reward}", s, "spellfirst_sft", COT, "cot_grpo.py",
                      ["--task", "letters_spellfirst", "--reward", reward])
            self.evaluate(f"spellfirst_grpo_{reward}", s, COT, *spelled)

        # 9b: one model with all the skills
        everything = ("cot", "tools", *spelled)
        self.sft("combined_sft", s, os.path.join(COMB, "data", "combined"), base="spell_sft", long=True)
        self.evaluate("combined_sft", s, SFT, *everything)
        self.grpo("combined_grpo", s, "combined_sft", COMB, "combined_grpo.py")
        self.evaluate("combined_grpo", s, COMB, *everything)

        # long direct-answer controls (about as many trained tokens per item as one CoT epoch)
        self.sft("direct_sft_10ep", s, task_dir("direct"), steps=5880, long=True)
        self.evaluate("direct_sft_10ep", s, SFT, "direct")
        self.sft("replay_direct_sft_10ep", s, task_dir("letters_direct_replay_spell"), base="spell_sft", steps=10600,
                 long=True)
        self.evaluate("replay_direct_sft_10ep", s, SFT, *direct)

        # filler-token control (Pfau et al., 2024): CoT prompt and layout, the steps replaced by 40 dots
        self.sft("filler_sft", s, task_dir("filler"))
        self.evaluate("filler_sft", s, SFT, "filler")
        self.grpo("filler_grpo", s, "filler_sft", COT, "cot_grpo.py", ["--task", "filler"])
        self.evaluate("filler_grpo", s, COT, "filler")


_first = task_dir("letters_spellfirst_replay_spell")
_ldir = task_dir("letters_direct_replay_spell")
TESTS = {  # name -> (task, data folder for the loss columns, word set)
    "cot": ("cot", task_dir("cot"), None),
    "direct": ("direct", task_dir("direct"), None),
    "filler": ("filler", task_dir("filler"), None),
    "tools": ("tools", os.path.join(TOOLS, "data", "tools"), None),
    "letters": ("letters", task_dir("letters"), None),
    "letters_seen": ("letters", task_dir("letters"), "--seen"),
    "letters_spelled": ("letters", task_dir("letters"), "--spelled"),
    "spellfirst": ("letters_spellfirst", _first, None),
    "spellfirst_seen": ("letters_spellfirst", _first, "--seen"),
    "spellfirst_spelled": ("letters_spellfirst", _first, "--spelled"),
    "letters_direct": ("letters_direct", _ldir, None),
    "letters_direct_seen": ("letters_direct", _ldir, "--seen"),
    "letters_direct_spelled": ("letters_direct", _ldir, "--spelled"),
    "spell": ("spell", task_dir("spell"), None),
    "spell_seen": ("spell", task_dir("spell"), "--seen"),
}


# ------------------------------------------------------------------ runner

class Runner:
    def __init__(self, tag):
        self.dir = os.path.join(ROOT, "data", "runs", tag)
        self.logs = os.path.join(self.dir, "logs")
        self.status = {}                                                   # stage -> done | failed | skipped
        self.env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        if os.name == "posix":                                             # less fragmentation while sampling
            self.env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    def marker(self, stage):
        return os.path.join(self.dir, "done", stage.name)

    def is_done(self, stage):
        return os.path.exists(self.marker(stage)) or (bool(stage.files) and all(map(complete, stage.files)))

    def run(self, stage):
        blocked = [d for d in stage.deps if self.status.get(d) != "done"]
        if self.is_done(stage):
            self.status[stage.name] = "done"
            return
        if blocked:
            self.status[stage.name] = "skipped"
            say(f"SKIP   {stage.name} (needs {', '.join(blocked)})")
            return
        log = os.path.join(self.logs, f"{stage.name}.log")
        os.makedirs(self.logs, exist_ok=True)
        for attempt in range(1, stage.tries + 1):
            say(f"start  {stage.name}" + (f" (try {attempt})" if attempt > 1 else ""))
            t0 = time.time()
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')} try {attempt}: {' '.join(map(str, stage.cmd))}\n")
                f.flush()
                code = subprocess.run([sys.executable, *map(str, stage.cmd)], cwd=stage.cwd, env=self.env, stdout=f,
                                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
            missing = [p for p in stage.files if not complete(p)]
            if code == 0 and not missing:
                if stage.strip:
                    strip_checkpoint(stage.strip)
                os.makedirs(os.path.dirname(self.marker(stage)), exist_ok=True)
                with open(self.marker(stage), "w") as f:
                    f.write(f"{time.time() - t0:.0f}\n")
                self.status[stage.name] = "done"
                say(f"done   {stage.name} ({(time.time() - t0) / 60:.1f} min){headline(stage, log)}")
                return
            say(f"FAILED {stage.name}: exit code {code}{', missing files' if missing else ''}; last lines of {log}:")
            print(tail(log, 12), flush=True)
        self.status[stage.name] = "failed"

    def run_parallel(self, stages, jobs):
        """CPU stages, up to `jobs` at once, each one after its dependencies."""
        left, running = list(stages), {}
        with ThreadPoolExecutor(jobs) as pool:
            while left or running:
                ready = [s for s in left if all(d in self.status for d in s.deps)]
                for s in ready[:jobs - len(running)]:
                    left.remove(s)
                    running[pool.submit(self.run, s)] = s
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in finished:
                    f.result()
                    del running[f]

    def failures(self, stages):
        return [s.name for s in stages if self.status.get(s.name) != "done"]


def say(text):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {text}", flush=True)


def complete(path):
    if not os.path.exists(path):
        return False
    return os.path.getsize(path) == SHARD_BYTES if os.path.basename(path).startswith("fineweb_") else True


def tail(path, n):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = re.split(r"[\r\n]+", f.read())
    return "\n".join("    " + x[:200] for x in [x for x in lines if x.strip()][-n:])


def headline(stage, log):
    if not stage.name.startswith("eval_"):
        return ""
    with open(log, encoding="utf-8", errors="replace") as f:
        hits = re.findall(r"success (\d+\.\d%)", f.read())
    return f" success {hits[-1]}" if hits else ""


def strip_checkpoint(path):
    """Keep weights + config only (the optimizer state is 2/3 of an SFT checkpoint)."""
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    torch.save({k: ckpt[k] for k in ("model", "config", "step", "val_loss") if k in ckpt}, path + ".tmp")
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ results

def result_files(tag):
    return sorted(glob.glob(os.path.join(POST, "*", "results", f"*_eval_{tag}_*")))


def summary_rows(tag):
    """One row per model x test: mean and sample std over seeds."""
    cells = {}
    for path in result_files(tag):
        m = re.search(rf"_eval_{tag}_(.+?)(?:_s(\d+))?__(\w+)\.json$", os.path.basename(path))
        if not m:
            continue
        with open(path) as f:
            r = json.load(f)
        letters = r.get("letters", {}).get("real", {})
        cells.setdefault((m[1], m[3]), []).append({
            "success": r["success"], "fully_correct": r["kinds"].get("correct", 0.0),
            "lucky": r["kinds"].get("lucky", 0.0), "exact_spelling": letters.get("exact"),
            "chat_loss": r["chat_test_loss"]})
    for path in glob.glob(os.path.join(GRPO, "data", "models", f"log_{tag}_plain_grpo_s*.csv")):
        with open(path) as f:
            last = [x["eval_success"] for x in csv.DictReader(f) if x["eval_success"]]
        if last:
            cells.setdefault(("plain_grpo", "1-digit sums (trained)"), []).append({"success": float(last[-1])})
    rows = []
    for (model, test), runs in cells.items():
        row = {"model": model, "test": test, "seeds": len(runs)}
        for k in ("success", "fully_correct", "lucky", "exact_spelling", "chat_loss"):
            v = [x[k] for x in runs if x.get(k) is not None]
            row[k] = round(statistics.mean(v), 4) if v else ""
            row[f"{k}_std"] = round(statistics.stdev(v), 4) if len(v) > 1 else ""
        rows.append(row)
    return rows


def collect(tag, runner):
    """Gather everything worth keeping in data/release/<tag> (hard links: no extra disk space)."""
    out = os.path.join(ROOT, "data", "release", tag)
    shutil.rmtree(out, ignore_errors=True)

    def add(path, folder, name=None):
        dst = os.path.join(out, folder, name or os.path.basename(path))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(path, dst)
        except OSError:
            shutil.copy2(path, dst)

    for d in MODEL_DIRS:
        for path in sorted(glob.glob(os.path.join(d, f"{tag}_*.pt"))):
            if os.path.basename(path) == f"{tag}_main.pt":
                os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
                dst = os.path.join(out, "checkpoints", f"{tag}_main.pt")
                shutil.copy2(path, dst)                                     # a copy: main.pt keeps its optimizer state
                strip_checkpoint(dst)
            else:
                add(path, "checkpoints")
        for path in glob.glob(os.path.join(d, f"log_{tag}_*")):
            add(path, "logs")
    for path in result_files(tag):
        add(path, "results")
    for path in glob.glob(os.path.join(runner.logs, "*.log")):
        add(path, "stage_logs")
    rows = summary_rows(tag)
    if rows:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{'model':28s} {'test':24s} {'seeds':>5s} {'success':>15s} {'fully correct':>15s} {'chat loss':>9s}")
        for r in rows:
            cell = {k: (f"{r[k]:.1%}" + (f" ± {100 * r[k + '_std']:.1f}" if r[k + "_std"] != "" else ""))
                    if r[k] != "" else "" for k in ("success", "fully_correct")}
            print(f"{r['model']:28s} {r['test']:24s} {r['seeds']:5d} {cell['success']:>15s} "
                  f"{cell['fully_correct']:>15s} {r['chat_loss']!s:>9s}")
    return out


def remove_smoke_files():
    for d in MODEL_DIRS:
        for path in glob.glob(os.path.join(d, f"{SMOKE_TAG}_*")) + glob.glob(os.path.join(d, f"log_{SMOKE_TAG}_*")):
            os.remove(path)
    for path in result_files(SMOKE_TAG):
        os.remove(path)
    for kind in ("runs", "release"):
        shutil.rmtree(os.path.join(ROOT, "data", kind, SMOKE_TAG), ignore_errors=True)


def lock(tag):
    """Two copies of this script on one GPU run out of memory: refuse to start the second."""
    folder = os.path.join(ROOT, "data", "runs")
    os.makedirs(folder, exist_ok=True)
    f = open(os.path.join(folder, f"{tag}.lock"), "w")
    try:
        if os.name == "posix":
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit("train_all.py is already running")
    return f


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument("--tag", default="m250", help="prefix of every output file")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--dpo", default=None, help="start from this DPO checkpoint: no pretraining, SFT or DPO")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="tokenizer processes")
    p.add_argument("--smoke", action="store_true", help="tiny model, a few steps per stage, files deleted at the end")
    p.add_argument("--only", default=None, help="regex: run only the matching stages and the stages they need")
    p.add_argument("--list", action="store_true", help="print the stages and exit")
    p.add_argument("--min_disk_gb", type=float, default=None)
    args = p.parse_args()
    assert min(args.seeds) >= 1, "seeds start at 1"
    assert re.fullmatch(r"[A-Za-z0-9]+", args.tag), "--tag: letters and digits only"
    assert not args.only or (args.dpo and not args.smoke), "--only needs --dpo (and no --smoke)"
    if args.smoke:
        args.tag, args.seeds = SMOKE_TAG, [1]

    runner = Runner(args.tag)
    data = data_stages(args.workers)
    if args.dpo or args.smoke:
        data = [s for s in data if not s.name.startswith("data_shards")]
    main_line = [] if args.dpo else main_stages(args.tag, args.smoke)
    dpo = os.path.abspath(args.dpo) if args.dpo else model_path(DPO, f"{args.tag}_dpo")
    grid = Grid(args.tag, dpo, args.smoke, [] if args.dpo else ["dpo"])
    grid.baseline()
    for s in args.seeds:
        grid.seed(s)
    if args.only:
        by_name = {s.name: s for s in data + grid.stages}
        keep = {n for n in by_name if re.search(args.only, n)}
        todo = list(keep)
        while todo:
            for d in by_name[todo.pop()].deps:
                if d in by_name and d not in keep:
                    keep.add(d)
                    todo.append(d)
        assert keep, f"no stage matches --only {args.only}"
        data = [s for s in data if s.name in keep]
        grid.stages = [s for s in grid.stages if s.name in keep]
    if args.smoke or args.only:
        check = []
    else:
        check = [Stage("check_smoke", [os.path.join(ROOT, "train_all.py"), "--smoke"], ROOT, tries=1)]

    everything = data + check + main_line + grid.stages
    if args.list:
        for s in everything:
            print(f"{'done' if runner.is_done(s) else '    '}  {s.name}")
        print(f"{len(everything)} stages, {sum(runner.is_done(s) for s in everything)} done")
        return 0

    keep = lock(args.tag)                                                   # noqa: F841  (held until exit)
    import torch
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU found")
    if args.dpo and not os.path.exists(dpo):
        sys.exit(f"not found: {dpo}")
    if not args.smoke and not runner.is_done(everything[-1]):
        free = shutil.disk_usage(ROOT).free / 1e9
        ckpt_gb = 0.6 if args.dpo else 1.1
        todo = sum(not runner.is_done(s) for s in main_line + grid.stages if not s.name.startswith("eval_"))
        need = args.min_disk_gb if args.min_disk_gb is not None else 10 + ckpt_gb * todo + (0 if args.dpo else 20)
        say(f"{torch.cuda.get_device_name(0)} | {free:.0f} GB free, about {need:.0f} GB needed | {len(everything)} stages")
        if free < need:
            sys.exit(f"not enough disk: {free:.0f} GB free, {need:.0f} GB needed (--min_disk_gb overrides)")
    if args.smoke:
        remove_smoke_files()

    t0 = time.time()
    runner.run_parallel(data, jobs=min(4, os.cpu_count() or 1))
    bad = runner.failures(data)
    if bad:
        sys.exit(f"data stages failed: {', '.join(bad)}. Fix and run the same command again.")
    for s in check:
        runner.run(s)
        if runner.failures([s]):
            sys.exit("the smoke test failed: see the log above. Nothing long was started.")
    for s in main_line:
        runner.run(s)
        if runner.failures([s]):
            sys.exit(f"{s.name} failed. Run the same command again to continue from its last checkpoint.")
    for s in grid.stages:
        runner.run(s)

    out = collect(args.tag, runner)
    bad = runner.failures(everything)
    say(f"{'ALL FINISHED' if not bad else 'FINISHED WITH FAILURES: ' + ', '.join(bad)} after "
        f"{(time.time() - t0) / 3600:.1f} h | {out}")
    if args.smoke and not bad:
        remove_smoke_files()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
