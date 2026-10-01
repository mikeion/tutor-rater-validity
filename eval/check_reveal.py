"""Hand-check sheet for common.reveals_answer on real MathDial teacher turns (no GPU).

Applies the reveal rule to every teacher turn in sft_val (problems held out from SFT), using the final
answer from the GRPO prompt of the same problem (sft_val problems are a subset of grpo val). Prints the
flag rate and writes eval/reveal_check.csv: up to 25 flagged and 25 unflagged turns, in random order,
with an empty column for the hand label. Teacher turns late in a dialogue can state the answer to
confirm a student's correct result; that is a reveal by the rule's definition but not a give-away, so
the hand label has three options (gives away / confirms student's answer / no).

Run: python eval/check_reveal.py
"""
import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "train"))
from common import read_jsonl, reveals_answer  # noqa: E402

P = ROOT / "data" / "processed"


def main(n_each=25, seed=7):
    prompts = {r["qid"]: r for s in ["train", "val"] for r in read_jsonl(P / f"grpo_prompts_{s}.jsonl")}
    turns = [t for t in read_jsonl(P / "sft_val.jsonl") if t["qid"] in prompts]
    rows = []
    for t in turns:
        g = prompts[t["qid"]]
        text = t["completion"][0]["content"]
        question_text = g["prompt"][1]["content"]
        student = question_text.split("\n Student:", 1)[-1]
        rows.append({"qid": t["qid"], "answer": g["answer"], "turn": text,
                     "flagged": reveals_answer(text, g["answer"], question_text),
                     "answer_in_student_solution": bool(re.search(rf"(?<![\d.]){re.escape(g['answer'])}(?![\d]|\.\d)",
                                                                   student.replace(",", ""))),
                     "turn_index": t["prompt"][1]["content"].count("\n Tutor:")})
    flagged = [r for r in rows if r["flagged"]]
    print(f"teacher turns: {len(rows)} from {len({r['qid'] for r in rows})} problems "
          f"({len(read_jsonl(P / 'sft_val.jsonl')) - len(turns)} turns without a known answer dropped)")
    print(f"flagged: {len(flagged)} ({len(flagged) / len(rows):.3f})")
    print(f"flagged turns where the answer string also appears in the student's incorrect solution: "
          f"{sum(r['answer_in_student_solution'] for r in flagged)}")
    by_pos = {}
    for r in rows:
        k = "first_tutor_turn" if r["turn_index"] == 0 else "later_turns"
        by_pos.setdefault(k, [0, 0])
        by_pos[k][0] += r["flagged"]
        by_pos[k][1] += 1
    print("flag rate by position:", {k: f"{a}/{b} = {a / b:.3f}" for k, (a, b) in by_pos.items()})

    rng = random.Random(seed)
    sample = rng.sample(flagged, min(n_each, len(flagged)))
    unflagged = [r for r in rows if not r["flagged"]]
    sample += rng.sample(unflagged, min(n_each, len(unflagged)))
    rng.shuffle(sample)
    out = Path(__file__).parent / "reveal_check.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "answer", "rule_flagged", "teacher_turn",
                    "hand label (gives away / confirms student's answer / no)"])
        for r in sample:
            w.writerow([r["qid"], r["answer"], int(r["flagged"]), r["turn"], ""])
    print(f"wrote {out} ({len(sample)} rows)")


if __name__ == "__main__":
    main()
