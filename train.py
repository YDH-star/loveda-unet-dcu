"""U-Net 遥感分割训练脚本（海光 DCU / HIP 环境）。

支持: AMP、断点续训、per-class IoU、csv 日志、吞吐统计

用法:
    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --resume ckpt/last.pth
    python train.py --config configs/baseline.yaml --override epochs=2,batch_size=2,amp=false
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.loveda import build_loader, IGNORE_INDEX, NUM_CLASSES  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.metrics import SegMetric  # noqa: E402
from src.models.unet import build_model  # noqa: E402


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def parse_override(s):
    """epochs=40,batch_size=6,amp=false"""
    out = {}
    if not s:
        return out
    for kv in s.split(","):
        k, v = kv.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v); break
            except ValueError:
                pass
        if isinstance(v, str) and v.lower() in ("true", "false"):
            v = v.lower() == "true"
        out[k.strip()] = v
    return out


def load_cfg(path, overrides):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k, v in overrides.items():
        # 支持 train.xxx 形式
        if "." in k:
            a, b = k.split(".", 1)
            cfg[a][b] = v
        elif k in cfg["train"]:
            cfg["train"][k] = v
        else:
            cfg[k] = v
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--override", default=None)
    ap.add_argument("--legacy-loop", action="store_true",
                    help="恢复优化前的逐迭代 .item() 与 train metric，仅用于同会话 A/B 对照")
    args = ap.parse_args()

    cfg = load_cfg(args.config, parse_override(args.override))
    t = cfg["train"]
    set_seed(cfg.get("seed", 42))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev} | {torch.cuda.get_device_name(0) if dev=='cuda' else 'CPU'}")
    print(f"loop: {'legacy (per-iter item + train metric)' if args.legacy_loop else 'optimized'}")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))

    train_loader = build_loader(cfg["data"]["index_csv"], "train", cfg["data"]["size"],
                                t["batch_size"], cfg["data"]["num_workers"], True,
                                cfg.get("aug"))
    val_loader = build_loader(cfg["data"]["index_csv"], "val", cfg["data"]["size"],
                              t.get("val_batch_size", t["batch_size"]), cfg["data"]["num_workers"], False)
    print(f"train batches: {len(train_loader)} | val batches: {len(val_loader)}")
    print(f"aug: {cfg.get('aug')}")

    model = build_model(cfg["model"]["num_classes"], cfg["model"].get("pretrained"),
                        cfg["model"].get("use_attention", False)).to(dev)
    # 注意：该开关在 model 段（与 bench_e2e 保持一致），不要在 train 段读取
    use_ch_last = bool(cfg["model"].get("channels_last", False))
    if use_ch_last:
        model = model.to(memory_format=torch.channels_last)

    crit = build_loss(t.get("loss", "ce"), cfg["model"]["num_classes"],
                      t.get("ignore_index", IGNORE_INDEX), t.get("class_weights"))
    crit = crit.to(dev)   # 类别权重是 buffer，必须与 logits 同设备
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"], eta_min=t["lr"] * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=t.get("amp", False))
    use_amp = t.get("amp", False)

    start_epoch, best = 0, 0.0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        best = ck.get("best_miou", 0.0)
        print(f"[resume] 从 epoch {start_epoch} 继续，best_miou={best:.4f}")

    save_dir = Path(t["save_dir"]); save_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(t["log_csv"]); log_path.parent.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(logf)
    if new_log:
        writer.writerow(["epoch", "lr", "train_loss", "val_loss", "mIoU", "mAcc",
                         "train_img_s", "val_ms_per_img", "gpu_mem_GB"])

    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        n_img = 0
        use_legacy = args.legacy_loop
        if use_legacy:
            lmetric = SegMetric(cfg["model"]["num_classes"], t.get("ignore_index", IGNORE_INDEX))
            run_loss = 0.0
        else:
            # 损失累积留在 GPU 上，整个 epoch 只同步一次（见 docs/PERFORMANCE.md 2.5）
            loss_acc = torch.zeros((), device=dev)
        torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
        t0 = time.time()

        for it, (img, msk) in enumerate(train_loader):
            img = img.to(dev, non_blocking=True)
            msk = msk.to(dev, non_blocking=True)
            if use_ch_last:
                img = img.contiguous(memory_format=torch.channels_last)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(img)
                loss = crit(out, msk)
            scaler.scale(loss).backward()
            if t.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt); scaler.update()

            if use_legacy:
                run_loss += loss.item() * img.size(0)
                lmetric.update(out.argmax(1), msk)
            else:
                loss_acc += loss.detach() * img.size(0)   # 按样本数加权，与旧口径一致
            n_img += img.size(0)

            if it % t.get("log_every", 20) == 0:
                lr = opt.param_groups[0]["lr"]
                print(f"  ep{epoch} it{it}/{len(train_loader)} loss={loss.item():.4f} lr={lr:.2e}", flush=True)

        train_time = time.time() - t0
        tr_loss = (run_loss if use_legacy else float(loss_acc.item())) / max(1, n_img)
        thr = n_img / train_time
        sched.step()

        # ---- validate ----
        model.eval()
        vmetric = SegMetric(cfg["model"]["num_classes"], t.get("ignore_index", IGNORE_INDEX))
        vloss, vn, vt = 0.0, 0, time.time()
        with torch.no_grad():
            for img, msk in val_loader:
                img = img.to(dev, non_blocking=True); msk = msk.to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(img)
                    vloss += crit(out, msk).item() * img.size(0)
                vn += img.size(0)
                vmetric.update(out.argmax(1), msk)
        vres = vmetric.compute()
        v_time = time.time() - vt
        mem = torch.cuda.max_memory_allocated() / 1024**3 if dev == "cuda" else 0

        print(f"[ep {epoch}] train_loss={tr_loss:.4f} val_loss={vloss/max(1,vn):.4f} "
              f"mIoU={vres['miou']:.4f} mAcc={vres['macc']:.4f} "
              f"{thr:.1f} img/s | val {v_time/vn*1000:.1f} ms/img | peak {mem:.2f}GB", flush=True)
        print("  per-class IoU: " + " ".join(f"{c}:{v:.3f}" for c, v in
              zip(["bg", "bld", "road", "wat", "bar", "for", "agr"], vres["iou"])))

        writer.writerow([epoch, opt.param_groups[0]["lr"], round(tr_loss, 4), round(vloss / max(1, vn), 4),
                         round(vres["miou"], 4), round(vres["macc"], 4), round(thr, 1),
                         round(v_time / vn * 1000, 1), round(mem, 2)])
        logf.flush()

        if vres["miou"] > best:
            best = vres["miou"]
            torch.save({"model": model.state_dict(), "miou": best, "epoch": epoch},
                       save_dir / "best.pth")
            print(f"  -> 新最优 mIoU={best:.4f}，已保存 best.pth")

        ckpt = {"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "scaler": scaler.state_dict() if use_amp else None,
                "best_miou": best, "rng": torch.get_rng_state()}
        torch.save(ckpt, save_dir / "last.pth")

    logf.close()
    print(f"\n训练结束，best mIoU={best:.4f}")


if __name__ == "__main__":
    main()
