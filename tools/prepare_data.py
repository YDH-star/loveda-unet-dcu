#!/usr/bin/env python
"""扫描 LoveDA 数据集，生成索引表 + 类别分布统计。

不预切片：LoveDA 原图 1024x1024，训练时动态随机裁剪，零预处理开销。
本脚本只负责：
  1. 建立 image/mask 配对索引 (index.csv)
  2. 统计每类像素占比 (class_dist.csv)  <- 报告里"类别不平衡"的证据
  3. 检查 no-data 情况

用法:
    python tools/prepare_data.py --data-root data/LoveDA --out-root data
    python tools/prepare_data.py --data-root data/LoveDA --out-root data --max-images 200
"""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]


def scan_split(split_root: Path, max_images: int = 0):
    """返回 [{image, mask, area, split}]，LoveDA 结构: split/Area/images_png/*.png"""
    rows = []
    if not split_root.is_dir():
        return rows
    for area in sorted(os.listdir(split_root)):
        img_dir = split_root / area / "images_png"
        msk_dir = split_root / area / "masks_png"
        if not img_dir.is_dir():
            continue
        imgs = sorted(img_dir.glob("*.png"))
        if max_images and len(imgs) > max_images:
            imgs = imgs[:max_images]
        for p in imgs:
            m = msk_dir / p.name
            if m.exists():
                rows.append({"image": str(p), "mask": str(m), "area": area})
            else:
                print(f"  [warn] 缺标签: {p.name}")
    return rows


def class_stats(rows, tag):
    """统计标签像素分布。LoveDA 原始标签: 0=no-data, 1..7=类别"""
    cnt = Counter()
    nodata_imgs = 0
    for r in rows:
        m = np.array(Image.open(r["mask"]), dtype=np.uint8)
        vals, counts = np.unique(m, return_counts=True)
        for v, c in zip(vals, counts):
            cnt[int(v)] += int(c)
        if (m == 0).mean() > 0.9:
            nodata_imgs += 1

    total_labeled = sum(v for k, v in cnt.items() if k != 0)
    print(f"\n[{tag}] 图像数 {len(rows)}，其中 >90% 为 no-data 的 {nodata_imgs} 张")
    print(f"{'id':>4} {'class':<12} {'pixels':>14} {'ratio':>8}")
    out = []
    for i in range(1, 8):
        px = cnt.get(i, 0)
        ratio = px / total_labeled if total_labeled else 0
        name = CLASSES[i - 1]
        print(f"{i:>4} {name:<12} {px:>14,} {ratio*100:>7.2f}%")
        out.append({"split": tag, "id": i, "class": name, "pixels": px, "ratio": round(ratio, 6)})
    nodata = cnt.get(0, 0)
    print(f"{'0':>4} {'no-data':<12} {nodata:>14,} {nodata/max(1, nodata+total_labeled)*100:>7.2f}% (忽略)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="LoveDA 解压后的根目录")
    ap.add_argument("--out-root", default="data", help="index.csv 输出目录")
    ap.add_argument("--max-images", type=int, default=0, help="每个 split 最多取多少张（调试用）")
    args = ap.parse_args()

    root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    all_rows, stats = [], []
    for split, sub in [("train", "Train"), ("val", "Val")]:
        rows = scan_split(root / sub, args.max_images)
        if not rows:
            print(f"[warn] {sub} 为空，跳过（检查路径: {root / sub}）")
            continue
        for r in rows:
            r["split"] = split
        all_rows.extend(rows)
        stats.extend(class_stats(rows, split))

    if not all_rows:
        raise SystemExit("没有找到任何数据，请检查 --data-root 是否正确")

    idx = out_root / "index.csv"
    with open(idx, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "mask", "area", "split"])
        w.writeheader()
        w.writerows(all_rows)

    dist = out_root / "class_dist.csv"
    with open(dist, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "id", "class", "pixels", "ratio"])
        w.writeheader()
        w.writerows(stats)

    print(f"\n索引表: {idx}  ({len(all_rows)} 条)")
    print(f"类别分布: {dist}")


if __name__ == "__main__":
    main()
