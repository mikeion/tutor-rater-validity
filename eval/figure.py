"""The two README figures, drawn from results/eval/report.json (run `make results` first). Needs matplotlib.

agreement.png  how often each rater and each guess picks the message people rated higher (composite test pairs)
length.png     pairs of a human tutor's message and a longer LLM message: how often each rater sides with people

Run from the repository root: python -m eval.figure
"""
import json

from matplotlib.figure import Figure

from train.common import ROOT

OUT = ROOT / "results" / "figures"
# Text, secondary text, grid lines and background, then one color per rater; the guesses are gray.
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
REWARD, JUDGE, GUESS = "#257de0", "#f47230", "#c4c4c4"


def bar(ax, y, b, color, label, height=0.6):
    """One horizontal bar with its 95% interval and a label at the end."""
    lo, hi = b["ci95"]
    ax.barh(y, b["mean"], height=height, color=color, zorder=2)
    ax.plot([lo, hi], [y, y], color=INK, lw=1.2, zorder=3)
    ax.text(hi + 0.015, y, f"{label}  {b['mean']:.0%}", va="center", ha="left", color=INK, fontsize=10)


def frame(ax, title, subtitle):
    """Axes from 0% to 100% with a line at 50% (a coin flip), a title and a one-line subtitle."""
    ax.set_xlim(0, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%\ncoin flip", "75%", "100%"])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, labelsize=9.5)
    ax.set_yticks([])
    ax.axvline(0.5, color=INK_2, lw=1, zorder=1)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")


def agreement(report):
    """Composite agreement of the two raters and the two guesses, sorted from highest to lowest."""
    a = report["composite"]["agreement"]
    rows = sorted([(a["reward_model"], REWARD, "Reward model (trained on the ratings)"),
                   (a["which_tutor"], GUESS, "Guess: pick the usually-preferred tutor"),
                   (a["judge"], JUDGE, "LLM judge (prompted, no training)"),
                   (a["longer_message"], GUESS, "Guess: pick the longer message")], key=lambda r: r[0]["mean"])
    fig = Figure(figsize=(8, 3.2))
    ax = fig.subplots()
    for y, (b, color, label) in enumerate(rows):
        bar(ax, y, b, color, label)
    frame(ax, "How often each one picks the message people rated higher",
          f"{a['reward_model']['n_pairs']:,} test pairs (composite score). Gray bars never read the message. "
          "Black lines: 95% intervals.")
    fig.tight_layout()
    fig.savefig(OUT / "agreement.png", dpi=160, facecolor=SURFACE)


def length(report):
    """On pairs of a human tutor's message and a longer LLM message, how often each rater sides with people."""
    groups = report["composite"]["human_vs_llm_length"]
    human = groups["people preferred human, human message shorter"]
    llm = groups["people preferred LLM, human message shorter"]
    fig = Figure(figsize=(8, 3.4))
    ax = fig.subplots()
    ys = {"human": (3.2, 2.5), "llm": (1.0, 0.3)}
    for key, g in [("human", human), ("llm", llm)]:
        bar(ax, ys[key][0], g["reward_model"], REWARD, "Reward model")
        bar(ax, ys[key][1], g["judge"], JUDGE, "LLM judge")
    ax.text(0, 3.75, f"People preferred the human tutor's message ({human['judge']['n_pairs']} pairs)",
            color=INK, fontsize=10, fontweight="bold")
    ax.text(0, 1.55, f"People preferred the LLM's message ({llm['judge']['n_pairs']} pairs)",
            color=INK, fontsize=10, fontweight="bold")
    ax.set_ylim(-0.2, 4.1)
    frame(ax, "How often each rater sides with people",
          "Composite pairs of a human tutor's message and a longer LLM message. Black lines: 95% intervals.")
    fig.tight_layout()
    fig.savefig(OUT / "length.png", dpi=160, facecolor=SURFACE)


def main():
    """Draw both figures from results/eval/report.json."""
    report = json.loads((ROOT / "results" / "eval" / "report.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    agreement(report)
    length(report)
    print(f"wrote {OUT / 'agreement.png'} and {OUT / 'length.png'}")


if __name__ == "__main__":
    main()
