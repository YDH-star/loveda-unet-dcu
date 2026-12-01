"""纯算力吞吐基准（P03 / P05 的依据）。

数据在显存里现造，不读盘，因此测出来的是模型的算力上限。
与 bench_loader 的结果对比即可判断「数据卡住」还是「算力封顶」。

    python tools/bench_compute.py
    python tools/bench_compute.py --batch-sizes 2 6 12 16 --iters 15

注意：fp16 行需要 GradScaler，否则梯度下溢会让 loss 变 NaN（这里只测吞吐，不关心收敛）。
"""
import argparse
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.unet import build_model  # noqa: E402


def run(model, crit, bs, dtype, iters, size=512, ch_last=False):
    dev = "cuda"
    x = torch.randn(bs, 3, size, size, device=dev)
    if ch_last:
        x = x.contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, 7, (bs, size, size), device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    use_amp = dtype != "fp32"
    amp_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    box = [float("nan")]

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        box[0] = loss.item()

    for _ in range(3):                     # 预热（含 cudnn 算法选择）
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    return bs * iters / dt, peak, box[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 6, 12])
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--channels-last", action="store_true", help="NHWC 内存格式")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    model = build_model(cfg["model"]["num_classes"], cfg["model"].get("pretrained")).cuda()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    crit = torch.nn.CrossEntropyLoss(ignore_index=255).cuda()
    print(f"device: {torch.cuda.get_device_name(0)} | size {args.size} | iters {args.iters} "
          f"| layout {'NHWC' if args.channels_last else 'NCHW'}")
    print(f"{'batch':>6} {'dtype':>6} {'img/s':>9} {'峰值显存':>10} {'loss':>8}")

    for dtype in args.dtypes:
        for bs in args.batch_sizes:
            try:
                ips, peak, loss = run(model, crit, bs, dtype, args.iters, args.size,
                                      args.channels_last)
                print(f"{bs:>6} {dtype:>6} {ips:>9.1f} {peak:>9.2f}G {loss:>8.3f}")
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"{bs:>6} {dtype:>6} {'OOM':>9}")
                    torch.cuda.empty_cache()
                else:
                    raise


if __name__ == "__main__":
    main()
