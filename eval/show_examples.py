"""Print test pairs from the downloaded data, so the numbers can be checked against the messages themselves.

MRBench text is not stored in this repository (the source has no license file), so the examples are read from
data/processed after `make data`.

    python eval/show_examples.py
        lists the composite pairs where people preferred the human tutor's shorter message and the judge did not
    python eval/show_examples.py --quality Mistake_Location --guess-wrong
        lists the pairs of one quality where the which-tutor guess is wrong, with what each rater did
    python eval/show_examples.py 429563766 Expert Llama318B [--quality composite]
        prints one pair in full: the conversation, both messages, every human rating, and both raters' answers
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "train")]
from common import DATA, DIMS, QUALITIES, read_jsonl  # noqa: E402
from report import HUMAN_TUTORS, load, words  # noqa: E402


def candidates(rows, quality, guess_wrong):
    if guess_wrong:
        return [r for r in rows if r["dimension"] == quality and r["which_tutor"] == 0.0]
    return [r for r in rows if r["dimension"] == quality and r["tutor_chosen"] in HUMAN_TUTORS
            and r["tutor_rejected"] not in HUMAN_TUTORS and words(r["chosen"]) < words(r["rejected"])
            and r["judge"] == 0.0]


def list_pairs(rows):
    print(f"{'people chose':14}{'over':14}{'words':>12}  {'reward model':12}  {'judge':9}  {'which-tutor':11}  conversation")
    for r in rows:
        ok = lambda v: "agrees" if v == 1.0 else "tie" if v == 0.5 else "disagrees"  # noqa: E731
        print(f"{r['tutor_chosen']:14}{r['tutor_rejected']:14}{words(r['chosen']):>5} vs {words(r['rejected']):<4}  "
              f"{ok(r['reward_model']):12}  {ok(r['judge']):9}  {ok(r['which_tutor']):11}  {r['conversation_id']}")
    print(f"\n{len(rows)} pairs")


def show_pair(rows, conversation, chosen, rejected, quality):
    match = [r for r in rows if r["conversation_id"] == conversation and r["dimension"] == quality
             and {r["tutor_chosen"], r["tutor_rejected"]} == {chosen, rejected}]
    if not match:
        sys.exit(f"No {quality} test pair for {chosen} and {rejected} in conversation {conversation}. "
                 "People may have rated the two messages the same on this quality.")
    r = match[0]
    labels = {x["tutor"]: x["labels"] for x in read_jsonl(DATA / "rm_eval_responses.jsonl")
              if x["conversation_id"] == conversation}
    print(f"Conversation {conversation}\n\n{r['prompt'][1]['content'].strip()}\n")
    for role, tutor, text in [("Preferred by people", r["tutor_chosen"], r["chosen"]),
                              ("Rated lower", r["tutor_rejected"], r["rejected"])]:
        ratings = ", ".join(f"{q.replace('_', ' ').lower()}: {labels[tutor][q]}" for q in QUALITIES)
        print(f"--- {role}: {tutor} ({words(text)} words)\n{text.strip()}\n[{ratings}]\n")
    print(f"On {quality}: reward model {'agrees' if r['reward_model'] == 1.0 else 'disagrees'} with people; "
          f"judge {'agrees' if r['judge'] == 1.0 else 'disagrees'} (P(preferred message better) = "
          f"{r['judge_p_chosen']:.2f}).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pair", nargs="*", help="conversation id and the two tutors")
    ap.add_argument("--quality", default="composite", choices=DIMS)
    ap.add_argument("--guess-wrong", action="store_true", help="list pairs where the which-tutor guess is wrong")
    args = ap.parse_args()
    rows = load()
    if args.pair:
        if len(args.pair) != 3:
            ap.error("give a conversation id and two tutor names")
        show_pair(rows, *args.pair, args.quality)
    else:
        list_pairs(candidates(rows, args.quality, args.guess_wrong))


if __name__ == "__main__":
    main()
