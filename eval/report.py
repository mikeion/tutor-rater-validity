"""Every reported statistic, computed without a GPU from the saved per-pair results.

The GPU stage (modal_app.py::validity_extra) saved, for each held-out test pair, whether the reward model and the
judge picked the message people rated higher (results/eval/validity_pairs.jsonl). This script joins that file to the
pairs built by data/prepare_data.py and computes, per quality:

    agreement            reward model, judge, which-tutor guess, longer-message guess
    differences          reward model minus judge, and each rater minus the which-tutor guess, with
                         Benjamini-Hochberg adjusted p-values across the five qualities
    by_gap               agreement by the size of the human rating gap (1 = "Yes" vs "To some extent")
    guess_wrong/right    agreement on pairs where the which-tutor guess is wrong / right. Chance is 0.5; a rater
                         that only knew the source would score 0 on the pairs where the guess is wrong.
    picks_longer         how often people, the reward model and the judge prefer the longer message
    human_vs_llm_length  pairs of a human tutor's message and an LLM's, split by which one people preferred and
                         by whether the human's message is the shorter one
    by_tutor             agreement on pairs involving each tutor

Every interval is a 95% percentile interval from 2,000 resamples of whole conversations.
tests/test_report.py checks that the agreements, gap accuracies, differences and by-tutor numbers equal the ones the
GPU stages saved in results/eval/validity.json and validity_extra.json.

Run from the repository root: python -m eval.report  (writes results/eval/report.json and prints the tables;
`make results` also saves the tables to results/eval/report.txt)
"""
from collections import defaultdict

from eval.guesses import HUMAN_TUTORS, accuracy_by_tutor, tutor_prior_correct
from eval.stats import benjamini_hochberg, cluster_bootstrap, paired_difference
from train.common import DATA, QUALITIES, ROOT, read_jsonl, save_json

ORDER = ["composite"] + QUALITIES  # the order of the rows in every table
RATERS = ["reward_model", "judge"]
PAIR_KEY = ("conversation_id", "dimension", "tutor_chosen", "tutor_rejected")  # identifies a pair in both files


def words(text):
    """Length of a message in words (split on whitespace)."""
    return len(text.split())


def load(scored_path=ROOT / "results" / "eval" / "validity_pairs.jsonl"):
    """The test pairs, each with what the reward model, the judge and the which-tutor guess did on it.

    The per-pair results file has no message text, so it is matched line by line to the pairs this code builds
    from the downloaded data. If the two do not describe the same pairs in the same order, stop.
    """
    train, test = read_jsonl(DATA / "pairs_train.jsonl"), read_jsonl(DATA / "pairs_test.jsonl")
    scored = read_jsonl(scored_path)
    if [tuple(p[k] for k in PAIR_KEY) for p in test] != [tuple(s[k] for k in PAIR_KEY) for s in scored]:
        raise SystemExit(f"{scored_path} does not describe the pairs in pairs_test.jsonl, in the same order")
    guess = tutor_prior_correct(train, test)
    return [p | {"reward_model": s["rm_correct"], "judge": s["judge_correct"], "judge_p_chosen": s["judge_p_chosen"],
                 "which_tutor": g} for p, s, g in zip(test, scored, guess)]


def boot(rows, key):
    """Mean of rows[key] with a 95% interval from resampling conversations."""
    return cluster_bootstrap([r[key] for r in rows], [r["conversation_id"] for r in rows])


def longer_message_correct(p):
    """1 if people chose the longer message, 0 if the shorter, 0.5 if the two have the same number of words."""
    lc, lr = words(p["chosen"]), words(p["rejected"])
    return 1.0 if lc > lr else 0.5 if lc == lr else 0.0


def picks_longer(rows, key):
    """Among pairs whose messages differ in length, how often the rater prefers the longer one.

    key=None gives the people's own rate: how often the message they rated higher is the longer one.
    """
    vals, clusters = [], []
    for r in rows:
        lc, lr = words(r["chosen"]), words(r["rejected"])
        if lc == lr:
            continue
        picks_chosen = 1.0 if key is None else r[key]
        vals.append(picks_chosen if lc > lr else 1.0 - picks_chosen)
        clusters.append(r["conversation_id"])
    return cluster_bootstrap(vals, clusters)


def human_vs_llm_group(p):
    """For a pair of one human tutor's message and one LLM's: who people preferred, and is the human's shorter."""
    human_chosen = p["tutor_chosen"] in HUMAN_TUTORS
    if human_chosen == (p["tutor_rejected"] in HUMAN_TUTORS):
        return None
    human, llm = (p["chosen"], p["rejected"]) if human_chosen else (p["rejected"], p["chosen"])
    preferred = "people preferred human" if human_chosen else "people preferred LLM"
    length = "human message shorter" if words(human) < words(llm) else "human message as long or longer"
    return f"{preferred}, {length}"


def by_group(rows, group_of, keys):
    """Split rows by group_of(row), skipping rows it maps to None, and summarize each key within each group."""
    groups = defaultdict(list)
    for r in rows:
        g = group_of(r)
        if g is not None:
            groups[g].append(r)
    return {g: {k: boot(rs, k) for k in keys} for g, rs in sorted(groups.items())}


def rating_gap(r):
    """How many points apart people rated the two messages of a pair."""
    return str(r["score_chosen"] - r["score_rejected"])


def quality_report(rows):
    """Every statistic for one quality's test pairs (the list in this file's docstring)."""
    rows = [r | {"longer_message": longer_message_correct(r)} for r in rows]
    return {
        "n_pairs": len(rows),
        "n_conversations": len({r["conversation_id"] for r in rows}),
        "agreement": {k: boot(rows, k) for k in RATERS + ["which_tutor", "longer_message"]},
        "differences": {
            "reward_model_minus_judge": paired_difference(
                [r["reward_model"] for r in rows], [r["judge"] for r in rows], [r["conversation_id"] for r in rows]),
            "reward_model_minus_which_tutor": paired_difference(
                [r["reward_model"] for r in rows], [r["which_tutor"] for r in rows],
                [r["conversation_id"] for r in rows]),
            "judge_minus_which_tutor": paired_difference(
                [r["judge"] for r in rows], [r["which_tutor"] for r in rows], [r["conversation_id"] for r in rows])},
        "by_gap": by_group(rows, rating_gap, RATERS),
        "guess_wrong": {k: boot([r for r in rows if r["which_tutor"] == 0.0], k) for k in RATERS},
        "guess_right": {k: boot([r for r in rows if r["which_tutor"] == 1.0], k) for k in RATERS},
        "picks_longer": {"people": picks_longer(rows, None)} | {k: picks_longer(rows, k) for k in RATERS},
        "human_vs_llm_length": by_group(rows, human_vs_llm_group, RATERS),
        "by_tutor": {k: accuracy_by_tutor(rows, [r[k] for r in rows]) for k in RATERS},
    }


def build(rows):
    """The report for every quality, with each comparison's p-values adjusted across the five qualities."""
    report = {d: quality_report([r for r in rows if r["dimension"] == d]) for d in ORDER}
    for name in ["reward_model_minus_judge", "reward_model_minus_which_tutor", "judge_minus_which_tutor"]:
        diffs = [report[d]["differences"][name] for d in ORDER]
        for diff, adj in zip(diffs, benjamini_hochberg([x["p_two_sided"] for x in diffs])):
            diff["p_bh"] = adj
    return report


def fmt(b):
    """A mean and its interval as text, e.g. 0.819 [0.777, 0.861]."""
    return f"{b['mean']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"


def fmt_p(p):
    """2,000 resamples cannot resolve p below 2 / 2001, so that floor prints as < 0.001."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def show(report):
    """The report as readable tables, the text saved in results/eval/report.txt."""
    out = ["Agreement with people on the held-out test pairs: the share of pairs where the rater prefers the message",
           "people rated higher. 95% intervals from resampling conversations.", ""]
    head = f"{'quality':24}{'pairs':>6}{'conv':>5}  {'reward model':22}{'LLM judge':22}{'which-tutor guess':22}longer-message guess"
    out.append(head)
    for d in ORDER:
        q = report[d]
        a = q["agreement"]
        out.append(f"{d:24}{q['n_pairs']:>6}{q['n_conversations']:>5}  {fmt(a['reward_model']):22}{fmt(a['judge']):22}"
                   f"{fmt(a['which_tutor']):22}{fmt(a['longer_message'])}")

    out += ["", "Paired differences (p from the bootstrap; BH = Benjamini-Hochberg adjusted across the five rows)"]
    for name, label in [("reward_model_minus_judge", "reward model - judge"),
                        ("reward_model_minus_which_tutor", "reward model - which-tutor guess"),
                        ("judge_minus_which_tutor", "judge - which-tutor guess")]:
        out.append(f"  {label}")
        for d in ORDER:
            x = report[d]["differences"][name]
            out.append(f"    {d:24}{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
                       f"   p {fmt_p(x['p_two_sided']):>7}   BH p {fmt_p(x['p_bh']):>7}")

    out += ["", "Agreement where the which-tutor guess is wrong (the usually-worse tutor wrote the better message) and right.",
            "Chance is 0.5; a rater that only knew who wrote each message would score 0 where the guess is wrong."]
    for d in ORDER:
        for name in ["guess_wrong", "guess_right"]:
            x = report[d][name]
            out.append(f"  {d:24}{name.replace('_', ' '):12}({x['reward_model']['n_pairs']:>3} pairs)  reward model "
                       f"{fmt(x['reward_model'])}  judge {fmt(x['judge'])}")

    out += ["", "Agreement by the size of the human rating gap"]
    for d in ORDER:
        for g, v in report[d]["by_gap"].items():
            out.append(f"  {d:24}gap {g}  ({v['reward_model']['n_pairs']:>3} pairs)  reward model "
                       f"{fmt(v['reward_model'])}  judge {fmt(v['judge'])}")

    out += ["", "How often each prefers the longer message (pairs whose messages differ in length)"]
    for d in ORDER:
        x = report[d]["picks_longer"]
        out.append(f"  {d:24}({x['people']['n_pairs']} pairs)  people {fmt(x['people'])}  reward model "
                   f"{fmt(x['reward_model'])}  judge {fmt(x['judge'])}")

    out += ["", "Pairs of a human tutor's message and an LLM's"]
    for d in ORDER:
        for g, v in report[d]["human_vs_llm_length"].items():
            out.append(f"  {d:24}{g:56}({v['judge']['n_pairs']:>3} pairs, {v['judge']['n_clusters']:>2} conv)  "
                       f"reward model {fmt(v['reward_model'])}  judge {fmt(v['judge'])}")
    return "\n".join(out)


def main():
    """Build the report from the saved per-pair results, save it as JSON and print the tables."""
    report = build(load())
    save_json(ROOT / "results" / "eval" / "report.json", report)
    print(show(report))


if __name__ == "__main__":
    main()
