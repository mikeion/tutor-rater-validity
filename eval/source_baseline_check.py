"""Does each reward model beat a "which tutor wrote it" guess on the same test pairs? (no GPU)

The which-tutor guess (validity_extra.tutor_prior_correct) predicts the winner of a test pair from each tutor's
win rate in the training pairs of the same quality. On the composite it reached 0.763, above the LLM judge,
so the reward model's accuracy could come from recognizing which tutor wrote a response. This script compares
the two on the same pairs:

    RM - prior   paired difference per pair, 95% interval from resampling conversations
    prior wrong  reward-model accuracy on pairs where the guess picks the rejected response (the usually-worse
                 tutor wrote the better one). A model that only knew the source would score near 0 here.

Inputs: data/processed/pairs_{train,test}.jsonl (from data/prepare_data.py) and results/eval/validity_pairs.jsonl
(per-pair reward-model and judge correctness from the GPU stage modal_app.py::validity_extra).

Run: python eval/source_baseline_check.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "train")]
from stats import cluster_bootstrap  # noqa: E402
from validity_extra import tutor_prior_correct  # noqa: E402

DIMS = ["composite", "Actionability", "Providing_Guidance", "Mistake_Identification", "Mistake_Location"]


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def main():
    train = read_jsonl(ROOT / "data" / "processed" / "pairs_train.jsonl")
    test = read_jsonl(ROOT / "data" / "processed" / "pairs_test.jsonl")
    scored = read_jsonl(ROOT / "results" / "eval" / "validity_pairs.jsonl")
    assert len(scored) == len(test), "validity_pairs.jsonl must come from the same pairs_test.jsonl"
    for a, b in zip(test, scored):
        assert (a["conversation_id"], a["dimension"], a["tutor_chosen"], a["tutor_rejected"]) == \
               (b["conversation_id"], b["dimension"], b["tutor_chosen"], b["tutor_rejected"])
    prior = tutor_prior_correct(train, test)
    fmt = lambda b: f"{b['mean']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"
    for d in DIMS:
        idx = [i for i, p in enumerate(test) if p["dimension"] == d]
        rm = [scored[i]["rm_correct"] for i in idx]
        judge = [scored[i]["judge_correct"] for i in idx]
        pr = [prior[i] for i in idx]
        cl = [test[i]["conversation_id"] for i in idx]
        diff = cluster_bootstrap([a - b for a, b in zip(rm, pr)], cl)
        print(f"\n{d}: {len(idx)} pairs, {len(set(cl))} conversations")
        print(f"  RM {sum(rm) / len(rm):.3f}   prior {sum(pr) / len(pr):.3f}   judge {sum(judge) / len(judge):.3f}")
        print(f"  RM - prior: {fmt(diff)}")
        for name, keep in [("prior wrong", 0.0), ("prior right", 1.0)]:
            sub = [k for k, v in enumerate(pr) if v == keep]
            b = cluster_bootstrap([rm[k] for k in sub], [cl[k] for k in sub])
            print(f"  when {name} ({len(sub)} pairs): RM {fmt(b)}   judge {sum(judge[k] for k in sub) / len(sub):.3f}")


if __name__ == "__main__":
    main()
