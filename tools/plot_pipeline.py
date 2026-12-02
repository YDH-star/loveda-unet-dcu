"""训练/评测流程示意图（矢量 SVG 输出）。

画三层的流水线：数据 → 训练 → 评测，并把每处改动的收益标注在它真正起作用的位置旁边 ——
这样读者能一眼看出"哪一档优化作用在哪个环节"，而不是只看到一串百分比。

    python tools/plot_pipeline.py
    # 输出 docs/figs/pipeline.svg（矢量，README 用）+ 一份 PNG 便于快速查看
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中英文混排需要 CJK 字体；svg.fonttype=path 会把文字转成矢量路径，
# 这样 README 里的 SVG 在任何机器上都能正常显示，不会变成方框。
plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "path"
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# 四类改动的配色：数据侧 / 算力侧 / CPU 侧 / 精度侧
C_DATA, C_COMPUTE, C_CPU, C_ACC = "#2E86AB", "#E8743B", "#7B4FA8", "#4C9F70"
INK, MUTED, LINE = "#1F2933", "#5B6B7B", "#B9C6D6"
BOX_FC = "#F7FAFD"


def box(ax, x0, x1, cy, h, title, sub=None, fc=BOX_FC, ec=LINE, lw=1.2, title_size=11.5,
        step=None):
    ax.add_patch(FancyBboxPatch((x0, cy - h / 2), x1 - x0, h,
                                boxstyle="round,pad=0.6,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    cx = (x0 + x1) / 2
    if sub:
        ax.text(cx, cy + 1.05, title, ha="center", va="center",
                fontsize=title_size, color=INK, fontweight="bold", zorder=3)
        ax.text(cx, cy - 1.65, sub, ha="center", va="center",
                fontsize=8.6, color=MUTED, zorder=3, linespacing=1.45)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=title_size,
                color=INK, fontweight="bold", zorder=3)
    if step is not None:                      # 步骤编号，消除跨层阅读顺序的歧义
        ax.text(x0 + 1.6, cy + h / 2 - 1.5, str(step), ha="center", va="center",
                fontsize=7.6, color=MUTED, zorder=4,
                bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=LINE, lw=0.7))


def arrow(ax, x0, x1, y, color=LINE):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=13,
                                 lw=1.3, color=color, shrinkA=1, shrinkB=1, zorder=1))


def pill(ax, cx, y, text, color):
    """带引线的收益标注。"""
    w = max(len(text) * 0.72 + 3.4, 12)
    ax.plot([cx, cx], [y + 3.4, y + 1.5], color=color, lw=0.9, ls=(0, (2, 2)), zorder=1)
    ax.add_patch(FancyBboxPatch((cx - w / 2, y - 1.5), w, 3.0,
                                boxstyle="round,pad=0.35,rounding_size=1.4",
                                fc=color, ec="none", alpha=0.14, zorder=2))
    ax.text(cx, y, text, ha="center", va="center", fontsize=8.4,
            color=color, fontweight="bold", zorder=3)


def lane(ax, y0, y1, label):
    ax.add_patch(FancyBboxPatch((1.5, y0), 127, y1 - y0,
                                boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc="#EEF2F7", ec="none", alpha=0.75, zorder=0))
    ax.text(3.4, (y0 + y1) / 2, label, rotation=90, ha="center", va="center",
            fontsize=9.2, color=MUTED, fontweight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figs/pipeline.svg")
    ap.add_argument("--png", default="/tmp/pipeline.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(13.2, 8.4), dpi=200)
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 84)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---------------- 标题 ----------------
    ax.text(1.5, 81.4, "LoveDA U-Net on Hygon DCU — pipeline and where each change acts",
            fontsize=14.5, fontweight="bold", color=INK, va="center")
    ax.text(1.5, 78.6, "mIoU 0.5128 → 0.5272 (weighted CE) → 0.5375 (TTA)   |   "
                       "30.4 → 52.2 img/s   |   138.7 → 70.4 s per epoch",
            fontsize=9.6, color=MUTED, va="center")

    # ---------------- 第一层：数据 ----------------
    lane(ax, 58, 76, "DATA")
    y1 = 68.5
    box(ax, 7, 30, y1, 9, "LoveDA dataset", "1024×1024 PNG + mask\n2,523 train / 1,669 val", step=1)
    box(ax, 36, 50, y1, 9, "index.csv", "path + split\n(可复现的划分)", step=2)
    box(ax, 56, 82, y1, 9, "DataLoader", "12 workers · batch 6\n8 种几何变换共用一组参数", step=3)
    box(ax, 88, 112, y1, 9, "512×512 batch", "ImageNet 归一化\npin_memory + 非阻塞拷贝", step=4)
    for a, b in ((30, 36), (50, 56), (82, 88)):
        arrow(ax, a + 0.8, b - 0.8, y1)
    pill(ax, 69, 62.6, "workers 4→8→12:  +16% train, −8% epoch time", C_DATA)

    # ---------------- 第二层：训练 ----------------
    lane(ax, 38, 56, "TRAIN")
    y2 = 48.5
    box(ax, 7, 32, y2, 9, "U-Net + ResNet34", "24.43 M params\nAMP fp16 (autocast + GradScaler)", step=5)
    box(ax, 38, 60, y2, 9, "weighted CE", "w = sqrt(1/freq), mean 1\nbg : barren = 1 : 2.62", step=6)
    box(ax, 66, 86, y2, 9, "AdamW + clip 1.0", "lr 1e-4 · cosine\n× 40 epochs", step=7)
    box(ax, 92, 112, y2, 9, "52.2 img/s", "70.4 s / epoch\npeak 1.50 GB", step=8)
    for a, b in ((32, 38), (60, 66), (86, 92)):
        arrow(ax, a + 0.8, b - 0.8, y2)
    pill(ax, 19.5, 42.6, "AMP: ceiling 43.8 → 54.4", C_COMPUTE)
    pill(ax, 73, 42.6, "loop: no per-iter sync  +17%", C_CPU)
    pill(ax, 103, 42.6, "显存 2.50 → 1.50 GB", C_COMPUTE)

    # ---------------- 第三层：评测 ----------------
    lane(ax, 18, 36, "EVAL")
    y3 = 28.5
    box(ax, 7, 30, y3, 9, "validation", "1,669 images\n中心裁剪（与标签同区域）", step=9)
    box(ax, 36, 58, y3, 9, "confusion matrix", "mIoU / per-class IoU\n累积全部像素再算", step=10)
    box(ax, 64, 88, y3, 9, "TTA · D4 group", "8 views (rot90 × hflip)\nsoftmax 概率平均", step=11)
    box(ax, 92, 112, y3, 9, "0.5375", "+2.47 pt vs baseline",
        fc="#EAF6EF", ec=C_ACC, lw=1.8, title_size=15, step=12)
    for a, b in ((30, 36), (58, 64), (88, 92)):
        arrow(ax, a + 0.8, b - 0.8, y3)
    pill(ax, 76, 22.6, "TTA: +1.03 pt (推理 2.64x)", C_ACC)
    pill(ax, 47, 22.6, "定位误差结构 → 指导损失设计", C_ACC)

    # ---------------- 图例 ----------------
    legend = [("data side", C_DATA), ("DCU compute", C_COMPUTE),
              ("host CPU", C_CPU), ("accuracy", C_ACC)]
    x = 7
    ax.text(x, 14.2, "change acts on:", fontsize=8.8, color=MUTED, va="center")
    x += 17
    for name, c in legend:
        ax.add_patch(FancyBboxPatch((x, 13.1), 1.8, 2.2, boxstyle="round,pad=0.2,rounding_size=0.6",
                                    fc=c, ec="none", alpha=0.85))
        ax.text(x + 2.6, 14.2, name, fontsize=8.8, color=INK, va="center")
        x += 17

    # ---------------- 底部说明 ----------------
    ax.text(7, 10.2, "分工：DCU 只做矩阵运算（卷积 / 反向）；8 核 CPU 负责 PNG 解码与增强（12 个 worker）、"
                     "训练循环记账、每次迭代 25 MB 的设备间搬运 —— 所以“CPU 侧”是一个真实存在的瓶颈面。",
            fontsize=8.6, color=MUTED, va="center")
    ax.text(7, 6.4, "瓶颈转移：数据侧 → 算力侧 → CPU 侧。"
                    "两侧同时紧张时，单改一侧的收益会被另一侧吃掉（AMP 单独只 +1.4%，与 worker 扩容叠加 +35%）。",
            fontsize=8.6, color=MUTED, va="center")
    ax.text(7, 2.6, "单轮速率为冷缓存；表中 52.2 / 70.4 s 为 40 轮中位数 —— 第 1 轮后数据集全部驻留页缓存，"
                    "单轮会低估约 17%。", fontsize=8.6, color=MUTED, va="center")

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, format="svg", bbox_inches="tight", facecolor="white")
    fig.savefig(args.png, bbox_inches="tight", facecolor="white")
    print(f"saved: {args.out}  (vector)")
    print(f"saved: {args.png}  (preview)")


if __name__ == "__main__":
    main()
