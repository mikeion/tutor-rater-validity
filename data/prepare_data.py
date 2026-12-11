"""Turn MRBench's human ratings of tutor responses into paired comparisons.

Inputs (data/raw/, fetched by data/download.py):
    mrbench_v3_devset.json  BEA 2025 shared task dev set: 300 conversations, each with responses from 7 LLMs and
                            an expert human tutor (and a novice human tutor in 76 of them), each response rated by
                            people on 4 qualities as Yes / To some extent / No
    MRBench_V2.json         NAACL 2025 release; adds the 13 conversations that are not in the dev set

Outputs (data/processed/):
    pairs_{train,val,test}.jsonl  one row per (conversation, chosen response, rejected response, quality)
    rm_eval_responses.jsonl       every rated response in the test conversations, for per-response scoring
    summary.json                  counts

A pair is two responses to the same conversation where people rated one higher on a quality. The "composite"
quality is the sum of the four ratings (0 to 8), kept only when the two responses differ by at least 2.
Splits are by conversation, from a seeded hash of its id, so no conversation appears in two splits.

Run from the repository root: python -m data.prepare_data
"""
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from train.common import ORDINAL, QUALITIES

RAW = Path(__file__).parent / "raw"
OUT = Path(__file__).parent / "processed"
# The instruction the reward model reads before each conversation.
SYSTEM = ("You are a math tutor. The student has shared work that may contain a mistake. "
          "Write your next message to the student: find the mistake and guide them toward fixing it "
          "without giving away the answer.")
COMPOSITE_MIN_GAP = 2


def split_of(key, val=0.15, test=0.15):
    """Assign a conversation to train, val or test from a hash of its id.

    The hash maps the id to a number in [0, 1): below 0.15 is test, below 0.30 is validation, the rest is training.
    The same id always lands in the same split on every machine, and every pair from one conversation goes with it.
    """
    u = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10_000 / 10_000
    return "test" if u < test else "val" if u < test + val else "train"


def load_mrbench():
    """Read both downloaded files into {conversation id: {"history": text, "responses": {tutor: {text, labels}}}}.

    The shared-task file has 300 conversations; MRBench_V2 adds the 13 that are not in it.
    """
    convs = {}
    for c in json.load(open(RAW / "mrbench_v3_devset.json")):
        convs[c["conversation_id"]] = {"history": c["conversation_history"], "responses": {
            t: {"text": r["response"], "labels": r["annotation"]} for t, r in c["tutor_responses"].items()}}
    for c in json.load(open(RAW / "MRBench_V2.json")):
        if c["conversation_id"] not in convs:
            convs[c["conversation_id"]] = {"history": c["conversation_history"], "responses": {
                t: {"text": r["response"], "labels": {d: r["annotation"][d] for d in QUALITIES}}
                for t, r in c["anno_llm_responses"].items()}}
    return convs


def prompt_messages(history):
    """The chat messages a model reads before the tutor's message: the instruction, then the conversation."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": history.strip()}]


def build_pairs(convs):
    """Every pair of messages in the same conversation that people rated differently, for each quality.

    The message rated higher is "chosen" and the other "rejected". Messages missing a rating are left out, and
    so are pairs whose two texts are identical. Composite pairs need a gap of at least COMPOSITE_MIN_GAP points.
    """
    rows = []
    for cid, conv in convs.items():
        rated = [(t, r) for t, r in conv["responses"].items()
                 if all(r["labels"].get(d) in ORDINAL for d in QUALITIES)]
        for (ta, a), (tb, b) in itertools.combinations(rated, 2):
            if a["text"].strip() == b["text"].strip():
                continue
            # Each message's rating on every quality as a number, and the composite as their sum.
            scores = {d: (ORDINAL[a["labels"][d]], ORDINAL[b["labels"][d]]) for d in QUALITIES}
            scores["composite"] = (sum(s[0] for s in scores.values()), sum(s[1] for s in scores.values()))
            for dim, (sa, sb) in scores.items():
                gap = abs(sa - sb)
                if gap == 0 or (dim == "composite" and gap < COMPOSITE_MIN_GAP):
                    continue
                if sa > sb:
                    (tc, chosen, sc), (tr, rejected, sr) = (ta, a, sa), (tb, b, sb)
                else:
                    (tc, chosen, sc), (tr, rejected, sr) = (tb, b, sb), (ta, a, sa)
                rows.append({"conversation_id": cid, "split": split_of(cid), "dimension": dim,
                             "prompt": prompt_messages(conv["history"]), "chosen": chosen["text"],
                             "rejected": rejected["text"], "tutor_chosen": tc, "tutor_rejected": tr,
                             "score_chosen": sc, "score_rejected": sr})
    return rows


def main():
    """Build the pairs, write one file per split, and write every test message for scoring one at a time."""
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

    summary = {"conversations": len(convs),
               "conversations_by_split": dict(Counter(split_of(cid) for cid in convs)),
               "pairs_by_split_dimension": {f"{s}/{d}": n for (s, d), n in
                                            sorted(Counter((r["split"], r["dimension"]) for r in pairs).items())}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
