"""端到端训练吞吐基准（P00 / P04 的依据）。

真实 DataLoader + 前向 + 反向 + 优化器步进，测出来的是训练时真正能拿到的 img/s。
与 bench_loader（数据上限）、bench_compute（算力上限）对照，即可定位瓶颈所在边。

    python tools/bench_e2e.py                       # 按 config 原样测
    python tools/bench_e2e.py --workers 8 --amp     # 测 L1 + AMP
    python tools/bench_e2e.py --no-val              # 跳过验证阶段
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import load_cfg, set_seed  # noqa: E402
from src.loveda import build_loader, IGNORE_INDEX  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.models.unet import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--no-val", action="store_true")
    args = ap.parse_args()

    over = {}
    if args.workers is not None:
        over["data.num_workers"] = args.workers
    if args.batch_size is not None:
        over["train.batch_size"] = args.batch_size
        over["train.val_batch_size"] = args.batch_size
    if args.amp:
        over["train.amp"] = True
    if args.channels_last:
        over["model.channels_last"] = True
    cfg = load_cfg(args.config, over)
    t = cfg["train"]
    set_seed(cfg.get("seed", 42))

    dev = "cuda"
    aug = cfg.get("aug")
    tr = build_loader(cfg["data"]["index_csv"], "train", cfg["data"]["size"],
                      t["batch_size"], cfg["data"]["num_workers"], True, aug)
    model = build_model(cfg["model"]["num_classes"], cfg["model"].get("pretrained")).to(dev)
    if cfg["model"].get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    crit = build_loss(t.get("loss", "ce"), cfg["model"]["num_classes"], t.get("ignore_index", IGNORE_INDEX))
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 1e-4))
    scaler = torch.amp.GradScaler("cuda", enabled=t.get("amp", False))

    def _off(v):
        """增强项是否等于「关闭」的默认值。"""
        if isinstance(v, (list, tuple)):
            return len(v) == 2 and v[0] == v[1] == 1.0
        return not v

    aug_cfg = cfg.get("aug") or {}
    aug_label = "off" if all(_off(v) for v in aug_cfg.values()) else "on"
    mode = (f"bs{t['batch_size']} nw{cfg['data']['num_workers']} "
            f"{'amp' if t.get('amp') else 'fp32'}"
            f"{' +ch_last' if cfg['model'].get('channels_last') else ''} aug={aug_label}")
    print(f"device: {torch.cuda.get_device_name(0)} | {mode} | iters {args.iters}")
    print("注意：本脚本只跑短程稳态，数据集的一小部分会留在页缓存中，"
          "绝对值通常高于整轮训练日志。跨配置比较请在相同条件下进行。")

    model.train()
    it = iter(tr)
    for i in range(args.iters):
        try:
            img, msk = next(it)
        except StopIteration:
            it = iter(tr); img, msk = next(it)
        img = img.to(dev, non_blocking=True); msk = msk.to(dev, non_blocking=True)
        if cfg["model"].get("channels_last"):
            img = img.contiguous(memory_format=torch.channels_last)
        if i == 5:                                  # 预热 5 步后开始计时
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0, n0 = time.time(), 0
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=t.get("amp", False)):
            loss = crit(model(img), msk)
        scaler.scale(loss).backward()
        if t.get("grad_clip"):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt); scaler.update()
        if i >= 5:
            n0 += img.size(0)
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"train: {n0 / dt:.1f} img/s | {dt / n0 * 1000:.1f} ms/样本 | "
          f"peak {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f}G")

    if not args.no_val:
        vl = build_loader(cfg["data"]["index_csv"], "val", cfg["data"]["size"],
                          t.get("val_batch_size", t["batch_size"]), cfg["data"]["num_workers"], False)
        model.eval()
        n = 0
        torch.cuda.synchronize()
        tv = time.time()
        with torch.no_grad():
            for img, msk in vl:
                img = img.to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=t.get("amp", False)):
                    out = model(img)
                n += out.size(0)
        torch.cuda.synchronize()
        print(f"val:   {n / (time.time() - tv):.1f} img/s | "
              f"{(time.time() - tv) / n * 1000:.1f} ms/img")


if __name__ == "__main__":
    main()
