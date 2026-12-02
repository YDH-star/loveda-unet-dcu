"""推理可视化：预测三联图 + 混淆矩阵。

两部分输出：
  1. 抽样网格：原图 / GT / 预测 / 错误图，每行一个样本，行标注该样本的 mIoU
  2. 混淆矩阵：全量验证集，按 GT 行归一化（对角线即各类召回），纵轴标注各类 IoU

    python tools/visualize.py
    python tools/visualize.py --n 6 --split val
    python tools/visualize.py --ckpt ckpt/final/best.pth --out-grid docs/figs/pred_grid.png

说明：只做推理，不训练，也不测吞吐 —— 因此单次测量即可，无需热身。
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.loveda import IGNORE_INDEX, MEAN, STD, LoveDA, build_loader  # noqa: E402
from src.metrics import SegMetric  # noqa: E402
from src.models.unet import build_model  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASS_NAMES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
# LoveDA 官方配色
PALETTE = np.array([
    [255, 255, 255],
    [255, 0, 0],
    [255, 255, 0],
    [0, 0, 255],
    [159, 129, 183],
    [0, 255, 0],
    [0, 255, 255],
], dtype=np.uint8)
IGNORE_COLOR = np.array([40, 40, 40], dtype=np.uint8)


def colorize(msk):
    """把类别图（含 255）转成 RGB。"""
    out = np.zeros((*msk.shape, 3), dtype=np.uint8)
    for c in range(len(PALETTE)):
        out[msk == c] = PALETTE[c]
    out[msk == IGNORE_INDEX] = IGNORE_COLOR
    return out


def denorm(t):
    """归一化张量还原为可视 RGB。"""
    m = torch.tensor(MEAN).view(3, 1, 1)
    s = torch.tensor(STD).view(3, 1, 1)
    return ((t.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def sample_iou(pred, gt, n_cls=7):
    """单张图的 mIoU（忽略 255）。"""
    valid = gt != IGNORE_INDEX
    if not valid.any():
        return float("nan")
    ious = []
    for c in range(n_cls):
        p, t = (pred == c) & valid, (gt == c) & valid
        u = (p | t).sum()
        if u:
            ious.append((p & t).sum() / u)
    return float(np.mean(ious)) if ious else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final_amp.yaml")
    ap.add_argument("--ckpt", default="ckpt/final/best.pth")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=5, help="抽样网格的行数")
    ap.add_argument("--min-classes", type=int, default=3,
                    help="只抽含至少这么多类别的样本，避免抽到几乎全背景的图")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-grid", default="docs/figs/pred_grid.png")
    ap.add_argument("--out-cm", default="docs/figs/confusion.png")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    t = cfg["train"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    size, n_cls = cfg["data"]["size"], cfg["model"]["num_classes"]
    ignore = t.get("ignore_index", IGNORE_INDEX)
    use_amp = t.get("amp", False) and dev == "cuda"

    model = build_model(n_cls, None, cfg["model"].get("use_attention", False)).to(dev)
    ck = torch.load(args.ckpt, map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"权重 {args.ckpt} | epoch {ck['epoch']} | 训练期 best mIoU {ck['miou']:.4f}")

    ds = LoveDA(cfg["data"]["index_csv"], split=args.split, size=size, train=False)
    print(f"{args.split} 共 {len(ds)} 张")

    # ---------- 1. 抽样网格 ----------
    # 先扫候选，筛掉类别过于单调的样本（否则会抽到近乎全背景的图，看不出分割效果）
    cand, step = [], max(1, len(ds) // 500)
    for i in range(0, len(ds), step):
        _, m = ds[i]
        present = [c for c in torch.unique(m).tolist() if c != ignore]
        if len(present) >= args.min_classes:
            cand.append(i)
    if len(cand) < args.n:                     # 兜底：不够就退回均匀抽样
        cand = list(range(0, len(ds), max(1, len(ds) // args.n)))
    idxs = [cand[int(k)] for k in np.linspace(0, len(cand) - 1, args.n).astype(int)]
    print(f"合格候选 {len(cand)} 张（≥{args.min_classes} 类），抽出: {idxs}")

    cols = ["image", "ground truth", "prediction", "error"]
    fig, axes = plt.subplots(len(idxs), 4, figsize=(13.5, 3.35 * len(idxs)), dpi=140)
    axes = np.atleast_2d(axes)

    for r, i in enumerate(idxs):
        img, msk = ds[int(i)]
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(img.unsqueeze(0).to(dev))
        pred = out.argmax(1)[0].cpu().numpy()
        gt = msk.numpy()

        valid = gt != ignore
        err = np.full(gt.shape, 255, dtype=np.uint8)
        err[valid & (pred == gt)] = 0        # 正确 -> 白
        err[valid & (pred != gt)] = 1        # 错误 -> 红
        err_rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
        err_rgb[err == 0] = [250, 250, 250]
        err_rgb[err == 1] = [200, 20, 20]
        err_rgb[err == 255] = [60, 60, 60]

        acc = (pred[valid] == gt[valid]).mean() if valid.any() else float("nan")
        panels = [denorm(img), colorize(gt), colorize(pred), err_rgb]
        for c, p in enumerate(panels):
            axes[r, c].imshow(p, interpolation="nearest")
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=11, fontweight="bold")
        miou_i = sample_iou(pred, gt, n_cls)
        axes[r, 0].text(0.02, 0.985, f"#{i}   mIoU {miou_i:.3f}   acc {acc:.3f}",
                        transform=axes[r, 0].transAxes, ha="left", va="top",
                        fontsize=8.5, color="white",
                        bbox=dict(fc="black", alpha=0.6, ec="none", pad=2.5))

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c / 255,
                             edgecolor="#999999", linewidth=0.7) for c in PALETTE]
    fig.legend(handles, CLASS_NAMES, loc="lower center", ncol=7, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Prediction samples from {args.split}  (epoch {ck['epoch']})",
                 fontsize=12.5, fontweight="bold", y=0.997)
    fig.tight_layout(rect=(0, 0.035, 1, 0.985))
    os.makedirs(os.path.dirname(args.out_grid), exist_ok=True)
    fig.savefig(args.out_grid, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved: {args.out_grid}")

    # ---------- 2. 混淆矩阵（全量） ----------
    loader = build_loader(cfg["data"]["index_csv"], args.split, size,
                          t.get("val_batch_size", 6), args.workers, False)
    metric = SegMetric(n_cls, ignore)
    with torch.no_grad():
        for img, msk in loader:
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(img.to(dev))
            metric.update(out.argmax(1), msk.to(dev))
    res = metric.compute()
    mat = metric.mat.astype(np.float64)
    row = mat.sum(1, keepdims=True)
    norm = np.divide(mat, np.maximum(row, 1)) * 100

    fig2, ax = plt.subplots(figsize=(8.2, 6.8), dpi=140)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
    for i in range(n_cls):
        for j in range(n_cls):
            if norm[i, j] >= 0.5:
                ax.text(j, i, f"{norm[i, j]:.1f}", ha="center", va="center",
                        fontsize=8.5, color="white" if norm[i, j] > 55 else "#333333")
    ax.set_xticks(range(n_cls)); ax.set_yticks(range(n_cls))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels([f"{n}\nIoU {v:.3f}" for n, v in zip(CLASS_NAMES, res["iou"])], fontsize=8.5)
    ax.set_xlabel("predicted", fontsize=10.5)
    ax.set_ylabel("ground truth", fontsize=10.5)
    ax.set_title(f"Confusion matrix (% of GT row) — mIoU {res['miou']:.4f}, "
                 f"mAcc {res['macc']:.4f}", fontsize=11.5, fontweight="bold")
    fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="% of ground-truth pixels")
    fig2.tight_layout()
    os.makedirs(os.path.dirname(args.out_cm), exist_ok=True)
    fig2.savefig(args.out_cm, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"saved: {args.out_cm}")
    print(f"mIoU={res['miou']:.4f} mAcc={res['macc']:.4f}")
    print("per-class: " + " ".join(f"{n[:3]}:{v:.3f}" for n, v in zip(CLASS_NAMES, res["iou"])))


if __name__ == "__main__":
    main()
