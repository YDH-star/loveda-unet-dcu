"""DataLoader 吞吐基准（P01 的依据）。

只测「取数据」这一段，不含前向反向，用来分离数据管线瓶颈。

    python tools/bench_loader.py
    python tools/bench_loader.py --workers 0 4 8 12 --batches 30 --aug e02

输出 img/s 与单样本耗时。若增加 worker 仍在单调上升，说明数据管线是瓶颈且未饱和。
"""
import argparse
import sys
import time
import os

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.loveda import build_loader  # noqa: E402

# 三档增强强度，用于量化「增强的 CPU 代价」
AUG_PRESETS = {
    "none": {"hflip": 0.0, "vflip": 0.0, "rot90": False,
             "scale": [1.0, 1.0], "rotate": 0.0, "color": 0.0},
    "baseline": {"hflip": 0.5, "vflip": 0.5, "rot90": True,
                 "scale": [1.0, 1.0], "rotate": 0.0, "color": 0.0},
    "e02": None,      # 从 configs/e02_aug.yaml 读取
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 4, 8])
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--aug", default="e02", choices=list(AUG_PRESETS))
    args = ap.parse_args()

    if AUG_PRESETS[args.aug] is None:
        AUG_PRESETS["e02"] = yaml.safe_load(open("configs/e02_aug.yaml"))["aug"]
    aug = AUG_PRESETS[args.aug]

    print(f"aug={args.aug} batch={args.batch_size} size={args.size} batches={args.batches}")
    print("注意：--batches 小的时候只覆盖数据集一小部分，重复读取会命中页缓存，"
          "绝对值偏高且后跑的配置占便宜。跨配置比较请保证 batches 远大于 worker 数，"
          "或改用整轮训练（train.py epochs=1）作为端到端口径。")
    print(f"{'workers':>8} {'img/s':>9} {'ms/样本':>9} {'相对 0':>8}")
    base = None
    for nw in args.workers:
        dl = build_loader(args.index, "train", args.size, args.batch_size, nw, True, aug)
        nb = max(1, min(args.batches, len(dl)))
        if nb > 3:                               # 预热：填满 worker 队列
            it_w = iter(dl)
            for _ in range(3):
                next(it_w)
            del it_w                             # persistent_workers 保证 worker 不重启
        it = iter(dl)
        t0 = time.time()
        n = seen = 0
        for x, _ in it:
            n += x.size(0); seen += 1
            if seen >= nb:
                break
        dt = time.time() - t0
        if n == 0:
            print(f"{nw:>8} {'数据集太小':>9}")
            continue
        ips = n / dt
        base = base or ips
        print(f"{nw:>8} {ips:>9.1f} {dt / n * 1000:>9.1f} {ips / base:>7.2f}x")


if __name__ == "__main__":
    main()
