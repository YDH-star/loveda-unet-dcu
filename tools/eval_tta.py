"""评测脚本：可选 TTA（D4 群 / 多尺度）。

D4 群 = {90° 整数倍旋转} × {水平翻转}，共 8 种变换。训练增强用的正是 hflip/vflip/rot90，
所以 TTA 选这一组与训练分布一致。做法是对每种变换前向一次、把输出**逆变换**回原坐标系，
再对 softmax 概率取平均。

    python tools/eval_tta.py                                  # 无 TTA，复现 best mIoU
    python tools/eval_tta.py --tta flip4                      # 4 种（含自身）
    python tools/eval_tta.py --tta d4                         # 8 种（D4 全群）
    python tools/eval_tta.py --tta d4 --scales 512 576 448    # 再加多尺度

注意：TTA 只影响评测，不改权重、不参与训练，因此不存在精度风险，只有耗时成本。
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.loveda import build_loader, IGNORE_INDEX  # noqa: E402
from src.metrics import SegMetric  # noqa: E402
from src.models.unet import build_model  # noqa: E402

CLASS_NAMES = ["bg", "bld", "road", "wat", "bar", "for", "agr"]


def d4_transforms():
    """返回 [(名称, 前向, 逆变换)]，共 8 个（D4 群）。

    前向 = (可选 hflip) 后接 rot90(k)；逆变换按相反顺序执行。
    """
    out = [("id", lambda x: x, lambda y: y)]
    for k in (1, 2, 3):
        out.append((f"r{90 * k}",
                    (lambda kk: lambda x: torch.rot90(x, kk, dims=(2, 3)))(k),
                    (lambda kk: lambda y: torch.rot90(y, -kk, dims=(2, 3)))(k)))
    # 翻转 + 旋转 的组合（另 4 个元素）
    for k in (0, 1, 2, 3):
        out.append((f"h_r{90 * k}",
                    (lambda kk: lambda x: torch.rot90(torch.flip(x, dims=(3,)), kk, dims=(2, 3)))(k),
                    (lambda kk: lambda y: torch.flip(torch.rot90(y, -kk, dims=(2, 3)), dims=(3,)))(k)))
    return out


def flip4_transforms():
    """4 种：自身、水平翻转、垂直翻转、双向翻转。"""
    return [
        ("id", lambda x: x, lambda y: y),
        ("h", lambda x: torch.flip(x, dims=(3,)), lambda y: torch.flip(y, dims=(3,))),
        ("v", lambda x: torch.flip(x, dims=(2,)), lambda y: torch.flip(y, dims=(2,))),
        ("hv", lambda x: torch.flip(x, dims=(2, 3)), lambda y: torch.flip(y, dims=(2, 3))),
    ]


def evaluate(model, loader, dev, num_classes, ignore, use_amp, transforms, scales):
    metric = SegMetric(num_classes, ignore)
    n_img, t0 = 0, time.time()
    with torch.no_grad():
        for img, msk in loader:
            img = img.to(dev, non_blocking=True)
            h, w = img.shape[-2:]
            prob = torch.zeros((img.size(0), num_classes, h, w), device=dev)
            n_views = 0
            for scale in scales:
                x = img if scale == h else F.interpolate(
                    img, size=(scale, scale), mode="bilinear", align_corners=False)
                for _, fwd, inv in transforms:
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model(fwd(x))
                    p = inv(out.float().softmax(1))
                    if p.shape[-2:] != (h, w):          # 缩放视图要插值回原尺寸
                        p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
                    prob += p
                    n_views += 1
            pred = (prob / n_views).argmax(1)
            metric.update(pred, msk.to(dev, non_blocking=True))
            n_img += img.size(0)
    r = metric.compute()
    return r, n_img, time.time() - t0, len(scales) * len(transforms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final_amp.yaml")
    ap.add_argument("--ckpt", default="ckpt/final/best.pth")
    ap.add_argument("--split", default="val")
    ap.add_argument("--tta", default="none", choices=["none", "flip4", "d4"])
    ap.add_argument("--scales", type=int, nargs="+", default=None)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    t = cfg["train"]
    dev = "cuda"
    size = cfg["data"]["size"]
    ignore = t.get("ignore_index", IGNORE_INDEX)
    n_cls = cfg["model"]["num_classes"]
    nw = args.workers if args.workers is not None else cfg["data"]["num_workers"]
    scales = args.scales or [size]

    transforms = {"none": d4_transforms()[:1], "flip4": flip4_transforms(),
                  "d4": d4_transforms()}[args.tta]

    model = build_model(n_cls, None, cfg["model"].get("use_attention", False)).to(dev)
    ck = torch.load(args.ckpt, map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"权重: {args.ckpt} | epoch {ck['epoch']} | 训练期 best mIoU {ck['miou']:.4f}")

    loader = build_loader(cfg["data"]["index_csv"], args.split, size,
                          args.batch_size, nw, False)
    r, n, dt, n_views = evaluate(model, loader, dev, n_cls, ignore,
                                 t.get("amp", False), transforms, scales)
    print(f"TTA={args.tta} x scales {scales} -> {n_views} 个视图/样本")
    print(f"mIoU={r['miou']:.4f}  mAcc={r['macc']:.4f}  "
          f"| {dt:.1f}s / {n} 张 = {dt / n * 1000:.1f} ms/img")
    print("per-class: " + " ".join(f"{c}:{v:.3f}" for c, v in zip(CLASS_NAMES, r["iou"])))


if __name__ == "__main__":
    main()
