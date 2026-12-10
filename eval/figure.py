"""The README figure, drawn from results/eval/report.json (run `make results` first). Needs matplotlib.

Left: agreement with people for each quality, reward model and judge, with the which-tutor guess for reference.
Right: composite pairs of a human tutor's message and an LLM's, split by which one people preferred and by whether
the human's message is the shorter one.

Run: python eval/figure.py  (writes results/figures/agreement.png)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
SERIES = {"reward_model": ("Reward model (trained)", "#257de0"), "judge": ("LLM judge (prompted)", "#f47230")}
QUALITY_LABELS = {"composite": "Composite", "Mistake_Identification": "Mistake identification",
                  "Mistake_Location": "Mistake location", "Providing_Guidance": "Providing guidance",
                  "Actionability": "Actionability"}
GROUPS = [("people preferred human, human message shorter", "People preferred the human's,\nwhich was shorter"),
          ("people preferred human, human message as long or longer", "People preferred the human's,\nwhich was as long or longer"),
          ("people preferred LLM, human message shorter", "People preferred the LLM's;\nthe human's was shorter"),
          ("people preferred LLM, human message as long or longer", "People preferred the LLM's;\nthe human's was as long or longer")]
XLIM = {"left": (0.45, 1.02), "right": (0.1, 1.02)}


def interval(ax, y, b, color, marker="o", filled=True):
    lo, hi = b["ci95"]
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.plot(b["mean"], y, marker=marker, ms=8, color=color, mfc=color if filled else SURFACE, mec=color if not filled
            else SURFACE, mew=2 if not filled else 1, zorder=3)


def style(ax, title, xlim):
    ax.set_xlim(*xlim)
    ax.set_xticks([t for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] if t >= xlim[0]])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, labelsize=9.5)
    ax.axvline(0.5, color=INK_2, lw=1, zorder=1)
    ax.text(0.5, 1.0, "chance ", color=INK_2, fontsize=8.5, ha="right", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xlabel("Agreement with people", color=INK_2, fontsize=9.5)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=14)


def main():
    report = json.loads((ROOT / "results" / "eval" / "report.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1]})
    fig.patch.set_facecolor(SURFACE)

    qualities = list(QUALITY_LABELS)
    for row, q in enumerate(qualities):
        y = len(qualities) - 1 - row
        agreement = report[q]["agreement"]
        interval(left, y + 0.22, agreement["reward_model"], SERIES["reward_model"][1])
        interval(left, y, agreement["judge"], SERIES["judge"][1])
        interval(left, y - 0.22, agreement["which_tutor"], INK_2, marker="D", filled=False)
    left.set_yticks(range(len(qualities)))
    left.set_yticklabels([f"{QUALITY_LABELS[q]}\n({report[q]['n_pairs']} pairs)" for q in reversed(qualities)])
    style(left, "Agreement on each quality", XLIM["left"])

    groups = report["composite"]["human_vs_llm_length"]
    for row, (key, label) in enumerate(GROUPS):
        y = len(GROUPS) - 1 - row
        interval(right, y + 0.15, groups[key]["reward_model"], SERIES["reward_model"][1])
        interval(right, y - 0.15, groups[key]["judge"], SERIES["judge"][1])
    right.set_yticks(range(len(GROUPS)))
    right.set_yticklabels([f"{label}\n({groups[key]['judge']['n_pairs']} pairs)" for key, label in reversed(GROUPS)],
                          fontsize=9)
    style(right, "Composite: a human tutor's message vs an LLM's", XLIM["right"])

    handles = [Line2D([], [], color=c, marker="o", ms=8, lw=2, mec=SURFACE, label=name) for name, c in SERIES.values()]
    handles.append(Line2D([], [], color=INK_2, marker="D", ms=7, lw=2, mfc=SURFACE, mew=2,
                          label="Which-tutor guess (never reads the message)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "Agreement = share of held-out test pairs where the rater prefers the message people rated "
             "higher. Lines are 95% intervals from resampling the 52 test conversations.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93), w_pad=3)
    out = ROOT / "results" / "figures" / "agreement.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
