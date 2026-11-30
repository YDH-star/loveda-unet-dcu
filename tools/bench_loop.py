"""训练循环开销的开关对照实验。

验证假设：每个迭代都做的 `loss.item()`（强制同步）与 `train metric.update`
（GPU→CPU 传输 + numpy bincount，且结果未被使用）占据了可观的墙钟时间。

做法：同一进程内交替多次运行四个变体，取中位数，避免缓存/预热差异影响结论。

    python tools/bench_loop.py
    python tools/bench_loop.py --iters 40 --rounds 3 --workers 8 --amp
    python tools/bench_loop.py --device cpu --size 64 --iters 2   # 逻辑自检

四个变体：
    V0  full       loss.item() + train metric   ← 当前 train.py 的行为
    V1  no_metric  loss.item() only
    V2  no_sync    仅 train metric
    V3  minimal    两者都不做                   ← 理论最优
"""
import argparse
import os
import statistics
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.loveda import build_loader, IGNORE_INDEX  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.metrics import SegMetric  # noqa: E402
from src.models.unet import build_model  # noqa: E402

VARIANTS = [
    ("V0 full", True, True),        # item + metric（train.py 现状）
    ("V1 no_metric", True, False),  # 只保留 item
    ("V2 no_sync", False, True),    # 只保留 metric
    ("V3 minimal", False, False),   # 两者都去掉
]


def next_batch(it, loader, dev):
    try:
        img, msk = next(it)
    except StopIteration:
        it = iter(loader)
        img, msk = next(it)
    return it, img.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)


def run_once(model, crit, opt, scaler, loader, iters, dev, size, use_amp,
             use_item, use_metric, n_cls, ignore, warmup=3):
    metric = SegMetric(n_cls, ignore) if use_metric else None
    model.train()
    it = iter(loader)
    run_loss = 0.0
    loss_acc = torch.zeros((), device=dev)

    for step in range(warmup + iters):
        it, img, msk = next_batch(it, loader, dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev, enabled=use_amp):
            out = model(img)
            loss = crit(out, msk)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        # ---- 被测试的两项开销 ----
        if use_item:
            run_loss += loss.item() * img.size(0)   # 每个迭代强制等 GPU
        else:
            loss_acc += loss.detach()               # 留在 GPU 上
        if use_metric:
            metric.update(out.argmax(1), msk)       # argmax + H2D 传输 + bincount

        if step == warmup - 1:
            if dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0, n = time.time(), 0
        if step >= warmup:
            n += img.size(0)

    if not use_item:
        run_loss = float(loss_acc.item())           # 整个测量区只同步一次
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    return n / dt, dt / n * 1000, run_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--index", default=None, help="默认取 config 里的 index_csv")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="跳过预训练权重（本地自检用）")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    t = cfg["train"]
    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA/DCU 不可用；本地自检请加 --device cpu --size 64")

    index = args.index or cfg["data"]["index_csv"]
    size = args.size or cfg["data"]["size"]
    bs = args.batch_size or t["batch_size"]
    nw = args.workers if args.workers is not None else cfg["data"]["num_workers"]
    ignore = t.get("ignore_index", IGNORE_INDEX)
    n_cls = cfg["model"]["num_classes"]

    loader = build_loader(index, "train", size, bs, nw, True, cfg.get("aug"))
    model = build_model(n_cls, None if args.no_pretrained else cfg["model"].get("pretrained")).to(dev)
    crit = build_loss(t.get("loss", "ce"), n_cls, ignore)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"])
    scaler = torch.amp.GradScaler(dev, enabled=args.amp)

    print(f"device={dev} size={size} bs={bs} nw={nw} amp={args.amp} "
          f"iters={args.iters} rounds={args.rounds}")
    print("交替轮转各变体，取中位数；V0 即 train.py 现状，V3 为理论最优\n")

    results = {name: [] for name, _, _ in VARIANTS}
    for r in range(args.rounds):
        for name, use_item, use_metric in VARIANTS:
            ips, ms, _ = run_once(model, crit, opt, scaler, loader, args.iters, dev,
                                  size, args.amp, use_item, use_metric, n_cls, ignore)
            results[name].append(ips)
            print(f"  round {r + 1}  {name:<14} {ips:6.1f} img/s  ({ms:5.1f} ms/样本)")

    print(f"\n{'变体':<14} {'中位数 img/s':>13} {'相对 V0':>9}  说明")
    notes = {
        "V0 full": "train.py 现状",
        "V1 no_metric": "去掉未使用的 train mIoU",
        "V2 no_sync": "去掉每迭代 .item() 同步",
        "V3 minimal": "两者都去掉",
    }
    base = statistics.median(results["V0 full"])
    for name, _, _ in VARIANTS:
        med = statistics.median(results[name])
        print(f"{name:<14} {med:>13.1f} {med / base:>8.2f}x  {notes[name]}")
    print("\nV1/V0 与 V2/V0 的比值即两项开销各自的贡献；V3/V0 是合计上限。")


if __name__ == "__main__":
    main()
