"""对比两次训练的验证集表现。

左：验证集 mIoU 曲线（标出各自峰值）
右：泛化间隙 val_loss − train_loss（越小说明过拟合越轻）

    python tools/compare_runs.py --a logs/train_baseline.csv --b logs/train_e02_aug.csv \
        --la "E00 baseline" --lb "E02 +aug" --out docs/figs/e02_vs_baseline.png
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def load(p):
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    d = {k: [] for k in rows[0]}
    for r in rows:
        for k in d:
            d[k].append(float(r[k]))
    d["epoch"] = [int(x) for x in d["epoch"]]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="logs/train_baseline.csv")
    ap.add_argument("--b", default="logs/train_e02_aug.csv")
    ap.add_argument("--c", default=None, help="可选的第三条曲线")
    ap.add_argument("--la", default="E00 baseline")
    ap.add_argument("--lb", default="E02 +aug")
    ap.add_argument("--lc", default="third run")
    ap.add_argument("--out", default="docs/figs/e02_vs_baseline.png")
    ap.add_argument("--title", default=None, help="图上方标题，默认按最佳 mIoU 自动生成")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    series = [(a, "#5B6B7B", args.la), (b, "#2E86AB", args.lb)]
    if args.c:
        series.append((load(args.c), "#C1121F", args.lc))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)

    # ---- 左：val mIoU ----
    for d, c, lab in series:
        i = max(range(len(d["mIoU"])), key=lambda k: d["mIoU"][k])
        ax1.plot(d["epoch"], d["mIoU"], color=c, lw=2.0,
                 label=f"{lab}  (best {d['mIoU'][i]:.4f} @ep{d['epoch'][i]})")
        ax1.scatter([d["epoch"][i]], [d["mIoU"][i]], s=55, color=c, zorder=5,
                    edgecolor="white", linewidth=1.1)
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("val mIoU")
    ax1.set_title("Validation mIoU", fontsize=12, fontweight="bold", loc="left")
    ax1.set_ylim(min(min(a["mIoU"]), min(b["mIoU"])) - 0.02,
                 max(max(a["mIoU"]), max(b["mIoU"])) + 0.03)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax1.grid(alpha=0.25, ls="--", lw=0.6)

    # ---- 右：泛化间隙 ----
    for d, c, lab in series:
        gap = [v - t for v, t in zip(d["val_loss"], d["train_loss"])]
        ax2.plot(d["epoch"], gap, color=c, lw=2.0, label=lab)
        ax2.fill_between(d["epoch"], gap, 0, color=c, alpha=0.06)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val_loss − train_loss")
    ax2.set_title("Generalization gap (lower is better)", fontsize=12, fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=9, loc="lower right")
    ax2.grid(alpha=0.25, ls="--", lw=0.6)

    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    bests = " / ".join(f"{max(d['mIoU']):.4f}" for d, _, _ in series)
    title = args.title or (f"best mIoU: {bests}")
    fig.suptitle(title, fontsize=11.5, color="#333333", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", facecolor="white")

    for d, _, lab in series:
        i = max(range(len(d["mIoU"])), key=lambda k: d["mIoU"][k])
        gap_end = d["val_loss"][-1] - d["train_loss"][-1]
        print(f"{lab:<14} best mIoU {d['mIoU'][i]:.4f} @ep{d['epoch'][i]:<3} "
              f"| 末轮 gap {gap_end:.3f} | 吞吐均值 {sum(d['train_img_s']) / len(d['train_img_s']):.1f} img/s")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
