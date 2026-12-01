"""性能优化瀑布图 + 每轮耗时分解。

关键：不同档的数字来自不同测量口径，混在一起会把"缓存效应"伪装成优化收益。
所以分两栏：

  左：单轮口径的优化瀑布（每个台阶都是一次真实改动，口径统一）
  右：多轮稳态与每轮耗时分解（训练 vs 验证各占多少）

  单轮口径：每个配置先热身、再测一整轮（冷启动），同一天、同一会话内完成
  多轮稳态：40 轮训练日志的中位数（第 2 轮起数据集已全部驻留页缓存）

    python tools/plot_waterfall.py

数据来源（均可回溯）：
  单轮链：docs/PERFORMANCE.md 2.3 / 2.5.1 节的 A/B/C/D/E 组
  多轮：logs/train_baseline.csv、logs/train_final_amp.csv 的中位数
"""
import argparse
import csv
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 单轮口径的逐档结果（同一天、同一会话、热身+整轮实测）----
# (标签, img/s, 相对上一档的改动说明)
CHAIN = [
    ("baseline\nw4 / fp32", 28.4, "起点"),
    ("+ workers 8", 32.9, "+4.5  (数据供给)"),
    ("+ AMP fp16", 38.2, "+5.3  (算力上限 43.8→54.4)"),
    ("+ loop fix", 44.9, "+6.7  (去掉每迭代 25MB 搬运)"),
]


def load_epoch_times(csv_path, train_n=2520, val_n=1669):
    """从训练日志算每轮耗时：train + val（各自取中位数）。"""
    rows = list(csv.DictReader(open(csv_path)))
    ips = statistics.median(float(r["train_img_s"]) for r in rows)
    vms = statistics.median(float(r["val_ms_per_img"]) for r in rows)
    return train_n / ips, val_n * vms / 1000, ips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="logs/train_baseline.csv")
    ap.add_argument("--final", default="logs/train_final_amp.csv")
    ap.add_argument("--out", default="docs/figs/waterfall.png")
    args = ap.parse_args()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), dpi=160,
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    # ---------- 左：单轮口径瀑布 ----------
    labels = [c[0] for c in CHAIN] + ["（未计入）"]
    values = [c[1] for c in CHAIN]
    colors = ["#5B6B7B", "#4C9F70", "#2E86AB", "#C1121F"]

    x = range(len(values))
    w = 0.62
    for i, (v, c) in enumerate(zip(values, colors)):
        ax1.bar(i, v, width=w, color=c, zorder=3)
        ax1.text(i, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=11, fontweight="bold", color=c)
        if i > 0:
            prev = values[i - 1]
            xa, xb = i - 1 + w / 2, i - w / 2 - 0.03     # 前一根右沿 → 本根左沿外侧
            # 阶梯连接：水平走一段，再垂直上升
            ax1.plot([xa, xb], [prev, prev], color="#777777", lw=1.0, zorder=4)
            ax1.annotate("", xy=(xb, v), xytext=(xb, prev),
                         arrowprops=dict(arrowstyle="-|>", color="#777777",
                                         lw=1.1, shrinkA=0, shrinkB=0), zorder=4)
            ax1.text((xa + xb) / 2, (v + prev) / 2, f"+{v - prev:.1f}",
                     ha="center", va="center", fontsize=9.5, fontweight="bold",
                     color="#C1121F", zorder=5,
                     bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))

    ax1.set_xticks(list(x))
    ax1.set_xticklabels([c[0] for c in CHAIN], fontsize=9)
    ax1.set_ylabel("training throughput (img/s)")
    ax1.set_title("Optimization waterfall — single-epoch basis",
                  fontsize=12, fontweight="bold", loc="left")
    ax1.set_ylim(0, max(values) * 1.22)
    ax1.grid(axis="y", alpha=0.25, ls="--", lw=0.6, zorder=0)
    ax1.text(0.02, 0.96, f"1.58x  (28.4 → 44.9)", transform=ax1.transAxes,
             fontsize=10.5, color="#C1121F", fontweight="bold", va="top")

    # ---------- 右：每轮耗时分解 ----------
    tb_tr, tb_va, ib = load_epoch_times(args.baseline)
    tf_tr, tf_va, iff = load_epoch_times(args.final)

    names = ["baseline\nfp32 / nw4", "final\namp / nw12"]
    tr = [tb_tr, tf_tr]
    va = [tb_va, tf_va]
    ax2.bar(names, tr, width=0.5, color="#2E86AB", label="training", zorder=3)
    ax2.bar(names, va, bottom=tr, width=0.5, color="#E8743B", label="validation", zorder=3)

    for i in range(2):
        ax2.text(i, tr[i] / 2, f"{tr[i]:.0f}s", ha="center", va="center",
                 color="white", fontsize=10, fontweight="bold")
        ax2.text(i, tr[i] + va[i] / 2, f"{va[i]:.0f}s", ha="center", va="center",
                 color="white", fontsize=10, fontweight="bold")
        ax2.text(i, tr[i] + va[i] + 3, f"{tr[i] + va[i]:.1f}s", ha="center",
                 va="bottom", fontsize=11.5, fontweight="bold", color="#333333")

    ax2.set_ylabel("seconds per epoch")
    ax2.set_title("Epoch wall time breakdown",
                  fontsize=12, fontweight="bold", loc="left")
    ax2.set_ylim(0, (tb_tr + tb_va) * 1.18)
    ax2.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax2.grid(axis="y", alpha=0.25, ls="--", lw=0.6, zorder=0)
    ax2.text(0.5, 0.60, f"{tb_tr + tb_va:.1f}s → {tf_tr + tf_va:.1f}s\n"
                        f"{(tb_tr + tb_va) / (tf_tr + tf_va):.2f}x faster",
             transform=ax2.transAxes, ha="center", fontsize=11.5,
             color="#C1121F", fontweight="bold")

    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.suptitle("Hygon DCU / U-Net training speedup: "
                 f"{ib:.1f} → {iff:.1f} img/s steady state "
                 f"({iff / ib:.2f}x), {tb_tr + tb_va:.0f} s → {tf_tr + tf_va:.0f} s per epoch",
                 fontsize=11.5, color="#333333", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"saved: {args.out}")
    print(f"单轮链: {values[0]:.1f} -> {values[-1]:.1f} = {values[-1] / values[0]:.2f}x")
    print(f"多轮稳态: {ib:.1f} -> {iff:.1f} = {iff / ib:.2f}x")
    print(f"每轮耗时: {tb_tr + tb_va:.1f}s -> {tf_tr + tf_va:.1f}s = "
          f"{(tb_tr + tb_va) / (tf_tr + tf_va):.2f}x")


if __name__ == "__main__":
    main()
