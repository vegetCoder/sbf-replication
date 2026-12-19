"""Draw the first observed SI tree using its exported node records."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def split_label(feature, cut):
    if feature in (1, 3):
        name = {1: "Age", 3: "Education"}[feature]
        return f"{name} < {cut:g} years?"
    levels = {2: ("Male", "Female"), 4: ("Widowed", "Divorced", "Never married", "Married"),
              5: ("CU", "MCI", "AD")}[feature]
    left = [name for code, name in enumerate(levels) if code < cut]
    assert 0 < len(left) < len(levels)
    return " or ".join(left).capitalize() + "?" if feature == 4 else " or ".join(left) + "?"


def draw(folder):
    with (folder / "si_single_first_tree.csv").open(newline="") as f:
        nodes = {int(r["path"]): r for r in csv.DictReader(f)}
    assert int(nodes[1]["n"]) == 1516
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10, 4.05))
    fig.subplots_adjust(left=.045, right=.955, top=.98, bottom=.05)
    ax.set(xlim=(-.08, 1.08), ylim=(-.33, 3.37))
    ax.axis("off")

    def branch(path, x, y, span):
        r = nodes[path]
        feature, n = int(r["feature"]), int(r["n"])
        if feature:
            left, right = 2*path, 2*path+1
            assert n == int(nodes[left]["n"]) + int(nodes[right]["n"])
            title = split_label(feature, float(r["cut"]))
            for child, direction, answer in ((left, -1, "Yes"), (right, 1, "No")):
                cx = x + direction*span/4
                ax.plot([x,cx], [y,y-1], color="#789091", lw=1.25, zorder=0)
                ax.text(x+.53*(cx-x), y-.53, answer, ha="center", va="center",
                        fontsize=8.5, color="#46595b", backgroundcolor="white")
                branch(child, cx, y-1, span/2)
        else:
            assert 2*path not in nodes and 2*path+1 not in nodes
            title = "Leaf"
        ax.text(x, y, title + f"\n$n={n:,}$".replace(",", "{,}"), ha="center", va="center",
                fontsize=10.5 if feature else 9.6, linespacing=1.45,
                color="white" if feature else "#274347",
                bbox=dict(boxstyle="round,pad=0.46", facecolor="#22565c" if feature else "#edf3f2",
                          edgecolor="#22565c" if feature else "#b4c8c7", linewidth=.8))

    branch(1, .5, 3, 1)
    stem = "adni_single_column_si_tree"
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    draw(parser.parse_args().folder)
