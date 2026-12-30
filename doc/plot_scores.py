"""Draw doc/scores.png from doc/scores.json: one bar for each level, from the easiest level to the hardest.

    pip install matplotlib
    python doc/plot_scores.py

scores.json holds the title, the model, the effort, the name of the score and the panels. A panel has a name and its
levels. A level has a name, a score in %, the 2 ends of its 95 % interval in %, and its number of items.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FOLDER = Path(__file__).resolve().parent
BAR, TEXT, MUTED, GRID, SURFACE = "#257de0", "#191919", "#666666", "#d9d9d9", "#ffffff"
FIGURE_SIZE = (10, 5.4)
BAR_WIDTH = 0.56


def draw_panel(axis, panel: dict) -> None:
    levels = panel["levels"]
    scores = [level["score"] for level in levels]
    lows = [level["score"] - level["interval_95"][0] for level in levels]
    highs = [level["interval_95"][1] - level["score"] for level in levels]
    axis.bar(range(len(levels)), scores, BAR_WIDTH, color=BAR, zorder=2)
    axis.errorbar(range(len(levels)), scores, yerr=[lows, highs], fmt="none", ecolor=TEXT, elinewidth=1.4, capsize=5,
                  zorder=3)
    for place, level in enumerate(levels):
        axis.annotate(f"{level['score']:.1f}", (place, level["interval_95"][1]), (0, 6), textcoords="offset points",
                      ha="center", fontsize=12, fontweight="bold", color=TEXT)
    axis.set_xticks(range(len(levels)), [f"{level['level']}\nn = {level['items']}" for level in levels])
    axis.set_title(panel["name"], fontsize=12, color=TEXT)


def style(axis) -> None:
    axis.set_facecolor(SURFACE)
    axis.set_ylim(0, 112)
    axis.set_yticks(range(0, 101, 20))
    axis.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    axis.tick_params(length=0, labelsize=11, labelcolor=MUTED)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(MUTED)


def draw(scores: dict):
    """The figure of the scores of one model: the panels side by side on the same axis."""
    panels = scores["panels"]
    figure, axes = plt.subplots(1, len(panels), figsize=FIGURE_SIZE, sharey=True, squeeze=False, facecolor=SURFACE,
                                width_ratios=[len(panel["levels"]) for panel in panels])
    for axis, panel in zip(axes[0], panels):
        style(axis)
        draw_panel(axis, panel)
    axes[0][0].set_ylabel(scores["score_name"], fontsize=12, color=MUTED)
    figure.suptitle(f"{scores['title']}: {scores['model']}, effort {scores['effort']}", fontsize=16, fontweight="bold",
                    color=TEXT)
    figure.supxlabel("easiest level → hardest level        black line: 95 % interval        n: number of "
                     f"{scores['item_name']}", fontsize=11, color=MUTED)
    figure.tight_layout()
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=FOLDER / "scores.json")
    parser.add_argument("--output", type=Path, default=FOLDER / "scores.png")
    arguments = parser.parse_args()
    figure = draw(json.loads(arguments.scores.read_text(encoding="utf-8")))
    figure.savefig(arguments.output, dpi=150)


if __name__ == "__main__":
    main()
