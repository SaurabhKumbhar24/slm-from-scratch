"""Step 8: tool-calling addition task. Prompt, call format, the calculator, the example layout, reward, error types.

    user:       What is 49 + 97? Use the calculator.
    assistant:  <tool>calc(49+97)</tool>        <- written by the model        (trained)
                <result>146</result>            <- inserted by run_tool, never by the model  (mask 0)
                Answer: 146<|im_end|>           <- written by the model        (trained)

Segments are tokenized separately (encode_ordinary per segment), exactly as at generation time: the model
stops after "</tool>", the loop appends the encoded RESULT segment, the model continues. Same token
boundaries in SFT data and at inference.

Pairs and splits are the CoT ones (04_CoT/cot_task.py): same 99 held-out 2-digit sums as plain GRPO (6.17)
and CoT (step 7), so all three cells of the paper grid are scored on the same problems.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "04_CoT"))
from cot_task import eval_pairs, split_pairs  # noqa: E402,F401  (re-exported for the tool scripts)

CALL_END = "</tool>"
CALL_RE = re.compile(r"<tool>calc\((-?\d+)\s*([+\-*])\s*(-?\d+)\)</tool>")


def make_prompt(a, b):
    return f"What is {a} + {b}? Use the calculator."


def call_text(a, b):
    return f"<tool>calc({a}+{b})</tool>"


def run_tool(text):
    """Run the LAST tool call in `text` (which ends with </tool>). Strict: only calc(x+y), calc(x-y), calc(x*y)
    with integers; no eval(). Returns the result string, or "error"."""
    calls = list(CALL_RE.finditer(text))
    if not calls or calls[-1].end() != len(text.rstrip()):
        return "error"
    x, op, y = calls[-1].groups()
    x, y = int(x), int(y)
    return str(x + y if op == "+" else x - y if op == "-" else x * y)


def result_text(result):
    """The segment the loop inserts after </tool>."""
    return f"\n<result>{result}</result>\n"


def make_segments(a, b):
    """The assistant turn as (text, trained) segments; the RESULT segment is never trained."""
    call = call_text(a, b)
    return [(call, True), (result_text(run_tool(call)), False), (f"Answer: {a + b}", True)]


def tool_reward(text, answer):
    """1.0 only if a valid call was made, a result came back, and the last integer after the last </result>
    equals the answer. Answering without the tool earns 0 (this cell tests tool use)."""
    if not CALL_RE.search(text) or "</result>" not in text:
        return 0.0
    numbers = re.findall(r"-?\d+", text.rsplit("</result>", 1)[1])
    if not numbers:
        return 0.0
    return 1.0 if int(numbers[-1]) == answer else 0.0


def classify(text, a, b):
    """correct | no_call (no <tool>) | bad_call (<tool> but not a valid calc call) |
    copy (valid call, but not calc(a+b)) | answer (right call and result, wrong final answer)."""
    if "<tool>" not in text:
        return "no_call"
    m = CALL_RE.search(text)
    if not m:
        return "bad_call"
    x, op, y = m.groups()
    if (int(x), op, int(y)) != (a, "+", b):
        return "copy"
    return "correct" if tool_reward(text, a + b) == 1.0 else "answer"


if __name__ == "__main__":
    full = "".join(t for t, _ in make_segments(49, 97))
    print(make_prompt(49, 97) + "\n" + full)
    assert run_tool(call_text(49, 97)) == "146"
    assert run_tool("<tool>calc(7*8)</tool>") == "56" and run_tool("<tool>calc(5-9)</tool>") == "-4"
    for bad in ["<tool>calc(__import__('os'))</tool>", "<tool>calc(1+2+3)</tool>", "<tool>calc(1+2)", "hello"]:
        assert run_tool(bad) == "error", bad
    assert tool_reward(full, 146) == 1.0 and classify(full, 49, 97) == "correct"
    assert tool_reward("Answer: 146", 146) == 0.0 and classify("Answer: 146", 49, 97) == "no_call"
    assert classify("<tool>calc(49 plus 97)</tool>", 49, 97) == "bad_call"
    t = call_text(49, 79) + result_text("128") + "Answer: 128"
    assert classify(t, 49, 97) == "copy"
    t = full.replace("Answer: 146", "Answer: 164")
    assert classify(t, 49, 97) == "answer" and tool_reward(t, 146) == 0.0
    assert all(tool_reward("".join(s for s, _ in make_segments(a, b)), a + b) == 1.0
               for a in range(100) for b in range(100))
    train, val = split_pairs()
    print(f"tool_task checks pass | train {len(train)} | val {len(val)} | eval {len(eval_pairs())}")
