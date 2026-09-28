"""Build SFT and preference-pair datasets from public tutoring data.

Inputs (data/raw/):
    mrbench_v3_devset.json  BEA 2025 shared task dev set: 300 conversations, 8 tutor responses each,
                            gold labels on 4 dimensions (Yes / To some extent / No)
    MRBench_V2.json         NAACL 2025 release; conversations not in the v3 dev set are added
    mathdial_{train,test}.jsonl  MathDial (CC BY 4.0), source of SFT tutor turns

Outputs (data/processed/):
    pairs_{train,val,test}.jsonl  one row per (conversation, chosen, rejected, dimension)
    sft_{train,val}.jsonl         MathDial teacher turns as prompt -> response
    rm_eval_responses.jsonl       every labeled response in the test split (for per-response scoring)
    grpo_prompts_{train,val}.jsonl  MathDial openings (problem + incorrect solution) with the final answer
    summary.json                  counts

Splits are by conversation (seeded hash), so no conversation appears in two splits, and any MathDial
dialogue whose problem appears anywhere in MRBench is dropped from SFT.
"""
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

RAW = Path(__file__).parent / "raw"
OUT = Path(__file__).parent / "processed"
DIMS = ["Mistake_Identification", "Mistake_Location", "Providing_Guidance", "Actionability"]
ORDINAL = {"Yes": 2, "To some extent": 1, "No": 0}
SYSTEM = ("You are a math tutor. The student has shared work that may contain a mistake. "
          "Write your next message to the student: find the mistake and guide them toward fixing it "
          "without giving away the answer.")
COMPOSITE_MIN_GAP = 2


def split_of(key, val=0.15, test=0.15):
    u = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10_000 / 10_000
    return "test" if u < test else "val" if u < test + val else "train"


def load_mrbench():
    """Conversation id -> {history, responses: {tutor: {text, labels}}}."""
    convs = {}
    for c in json.load(open(RAW / "mrbench_v3_devset.json")):
        convs[c["conversation_id"]] = {"history": c["conversation_history"], "responses": {
            t: {"text": r["response"], "labels": r["annotation"]} for t, r in c["tutor_responses"].items()}}
    for c in json.load(open(RAW / "MRBench_V2.json")):
        if c["conversation_id"] not in convs:
            convs[c["conversation_id"]] = {"history": c["conversation_history"], "responses": {
                t: {"text": r["response"], "labels": {d: r["annotation"][d] for d in DIMS}}
                for t, r in c["anno_llm_responses"].items()}}
    return convs


def prompt_messages(history):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": history.strip()}]


def build_pairs(convs):
    rows = []
    for cid, c in convs.items():
        resp = [(t, r) for t, r in c["responses"].items() if all(r["labels"].get(d) in ORDINAL for d in DIMS)]
        for (ta, a), (tb, b) in itertools.combinations(resp, 2):
            if a["text"].strip() == b["text"].strip():
                continue
            scores = {}
            for d in DIMS:
                scores[d] = (ORDINAL[a["labels"][d]], ORDINAL[b["labels"][d]])
            scores["composite"] = (sum(s[0] for s in scores.values()), sum(s[1] for s in scores.values()))
            for dim, (sa, sb) in scores.items():
                gap = abs(sa - sb)
                if gap == 0 or (dim == "composite" and gap < COMPOSITE_MIN_GAP):
                    continue
                (tc, c_), (tr, r_), sc, sr = ((ta, a), (tb, b), sa, sb) if sa > sb else ((tb, b), (ta, a), sb, sa)
                rows.append({"conversation_id": cid, "split": split_of(cid), "dimension": dim,
                             "prompt": prompt_messages(c["history"]), "chosen": c_["text"], "rejected": r_["text"],
                             "tutor_chosen": tc, "tutor_rejected": tr, "score_chosen": sc, "score_rejected": sr})
    return rows


def mathdial_sft(mrbench_histories):
    """Every teacher turn after the first, with the MRBench-style opening (problem + incorrect solution)."""
    rows = []
    for s in ["train", "test"]:
        for line in open(RAW / f"mathdial_{s}.jsonl"):
            d = json.loads(line)
            if any(d["question"].strip()[:80] in h for h in mrbench_histories):
                continue
            opening = (f"Tutor: Hi, could you please provide a step-by-step solution for the question below? "
                       f"The question is: {d['question'].strip()}\n Student: {d['student_incorrect_solution'].strip()}")
            turns = [t for t in d["conversation"].split("|EOM|") if t.strip()]
            history = opening
            for t in turns:
                speaker, _, text = t.partition(":")
                text = re.sub(r"^\s*\([a-z]+\)", "", text).strip()  # drop MathDial move tags like (probing)
                if not text:
                    continue
                if speaker.strip() == "Teacher":
                    rows.append({"qid": str(d["qid"]), "split": "val" if split_of(str(d["qid"]), 0.05, 0) == "val" else "train",
                                 "prompt": prompt_messages(history), "completion": [{"role": "assistant", "content": text}]})
                    history += f"\n Tutor: {text}"
                else:
                    history += f"\n Student: {text}"
    return rows


def final_answer(ground_truth):
    """GSM8K-style solutions end with the answer as the last number."""
    nums = re.findall(r"-?\d[\d,]*\.?\d*", ground_truth)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def mathdial_grpo_prompts(mrbench_histories):
    rows, seen = [], set()
    for s in ["train", "test"]:
        for line in open(RAW / f"mathdial_{s}.jsonl"):
            d = json.loads(line)
            q = d["question"].strip()
            if q in seen or any(q[:80] in h for h in mrbench_histories):
                continue
            seen.add(q)
            ans = final_answer(d["ground_truth"])
            if ans is None:
                continue
            opening = (f"Tutor: Hi, could you please provide a step-by-step solution for the question below? "
                       f"The question is: {q}\n Student: {d['student_incorrect_solution'].strip()}")
            rows.append({"qid": str(d["qid"]), "split": "val" if split_of(str(d["qid"]), 0.1, 0) == "val" else "train",
                         "prompt": prompt_messages(opening), "answer": ans})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    convs = load_mrbench()
    pairs = build_pairs(convs)
    for s in ["train", "val", "test"]:
        with open(OUT / f"pairs_{s}.jsonl", "w") as f:
            for r in pairs:
                if r["split"] == s:
                    f.write(json.dumps(r) + "\n")
    with open(OUT / "rm_eval_responses.jsonl", "w") as f:
        for cid, c in convs.items():
            if split_of(cid) == "test":
                for t, r in c["responses"].items():
                    f.write(json.dumps({"conversation_id": cid, "tutor": t, "prompt": prompt_messages(c["history"]),
                                        "response": r["text"], "labels": r["labels"]}) + "\n")

    sft = mathdial_sft([c["history"] for c in convs.values()])
    for s in ["train", "val"]:
        with open(OUT / f"sft_{s}.jsonl", "w") as f:
            for r in sft:
                if r["split"] == s:
                    f.write(json.dumps(r) + "\n")

    grpo = mathdial_grpo_prompts([c["history"] for c in convs.values()])
    for s in ["train", "val"]:
        with open(OUT / f"grpo_prompts_{s}.jsonl", "w") as f:
            for r in grpo:
                if r["split"] == s:
                    f.write(json.dumps(r) + "\n")

    conv_split = Counter(split_of(cid) for cid in convs)
    summary = {"conversations": len(convs), "conversations_by_split": dict(conv_split),
               "pairs_by_split_dimension": {f"{s}/{d}": n for (s, d), n in
                                            sorted(Counter((r["split"], r["dimension"]) for r in pairs).items())},
               "sft_examples": dict(Counter(r["split"] for r in sft)),
               "sft_dialogues": len({r["qid"] for r in sft}),
               "grpo_prompts": dict(Counter(r["split"] for r in grpo))}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
