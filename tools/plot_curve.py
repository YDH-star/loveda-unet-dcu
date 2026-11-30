"""Plot training curves from logs/train_baseline.csv.

Usage:
    python tools/plot_curve.py
    python tools/plot_curve.py --csv logs/train_e01.csv --out docs/figs/e01_curve.png

Requires matplotlib (local machine only, not needed on the DCU node).
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def load(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    data = {k: [] for k in rows[0].keys()}
    for r in rows:
        for k in data:
            data[k].append(float(r[k]))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="logs/train_baseline.csv")
    ap.add_argument("--out", default="docs/figs/training_curve.png")
    args = ap.parse_args()

    d = load(args.csv)
    ep = [int(x) for x in d["epoch"]]

    best_i = max(range(len(ep)), key=lambda i: d["mIoU"][i])
    best_ep, best_miou = ep[best_i], d["mIoU"][best_i]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)

    # ---- left: loss ----
    ax1.plot(ep, d["train_loss"], color="#2E86AB", lw=2.0, label="train loss")
    ax1.plot(ep, d["val_loss"], color="#E8743B", lw=2.0, label="val loss")
    ax1.axhline(1.946, color="#9AA0A6", ls=":", lw=1.2)
    ax1.text(ep[0] + 0.5, 1.925, "ln(7) = 1.946  (random-guess bound)",
             fontsize=8.5, color="#6B7280", va="top")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy loss")
    ax1.set_title("Loss", fontsize=12, fontweight="bold", loc="left")
    ax1.set_ylim(0.45, 2.05)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    ax1.grid(alpha=0.25, ls="--", lw=0.6)

    # ---- right: mIoU ----
    ax2.plot(ep, d["mIoU"], color="#2A9D8F", lw=2.2, label="val mIoU")
    ax2.scatter([best_ep], [best_miou], s=70, color="#C1121F", zorder=5,
                edgecolor="white", linewidth=1.2,
                label=f"best {best_miou:.4f} @ ep{best_ep}")
    ax2.annotate(f"{best_miou:.4f}",
                 xy=(best_ep, best_miou), xytext=(best_ep - 5.5, best_miou + 0.018),
                 fontsize=9, color="#C1121F", fontweight="bold")

    # shade the post-peak region
    if best_ep < ep[-1]:
        ax2.axvspan(best_ep, ep[-1], color="#C1121F", alpha=0.07, lw=0)
        mid_y = (min(d["mIoU"]) + max(d["mIoU"])) / 2
        ax2.text((best_ep + ep[-1]) / 2, mid_y, "post-peak  overfitting",
                 rotation=90, ha="center", va="center", fontsize=8.5,
                 color="#9B2226")

    ax2.set_xlabel("epoch")
    ax2.set_ylabel("mIoU")
    ax2.set_title("Validation mIoU", fontsize=12, fontweight="bold", loc="left")
    ax2.set_ylim(min(d["mIoU"]) - 0.02, max(d["mIoU"]) + 0.055)
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    ax2.grid(alpha=0.25, ls="--", lw=0.6)

    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.suptitle("LoveDA U-Net / ResNet34 baseline  |  batch 6, fp32, 512x512, Hygon DCU",
                 fontsize=11.5, color="#333333", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"saved: {args.out}  (best mIoU {best_miou:.4f} @ epoch {best_ep})")


if __name__ == "__main__":
    main()
