"""增强对齐性自检。

分两组测试：

A. 几何对齐 —— 构造「图像像素 = 标签值」的合成样本，关闭色彩抖动，
   增强后要求图像像素与标签逐一对应。任何一处裁剪/缩放/旋转只作用于图像
   或只作用于标签，都会表现为大面积不匹配（历史上的验证集错位 bug 约 75%）。

B. 色彩不改标签 —— 固定同一随机种子跑两次（一次关色彩、一次开色彩），
   要求两次的标签数组完全相同、而图像确实发生变化。

    python tools/check_aug.py
"""
import csv
import os
import random
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.loveda import (  # noqa: E402
    DEFAULT_AUG, IGNORE_INDEX, MEAN, STD, LoveDA, _augment_train, remap_mask,
)

TOL = 0.02          # 几何测试允许的不匹配比例：插值在类别边界处有 1 像素差异
GEO = {**DEFAULT_AUG, "scale": [0.8, 1.25], "rotate": 8.0}   # 纯几何，无色彩


def make_pair(size=1024, block=256):
    """构造 (图像, 原始标签, 重映射后的标签)。

    图像三通道 = 重映射后的标签值，因此「图像像素 == 标签」是唯一正确状态。
    块取 256（4x4 网格）是为了让类别边界像素占比足够低，
    避免插值差异淹没真实错位。
    """
    raw = np.zeros((size, size), dtype=np.uint8)
    for i in range(0, size, block):
        for j in range(0, size, block):
            raw[i:i + block, j:j + block] = 1 + ((i // block) * 3 + (j // block)) % 7
    raw[:block // 2, :] = 0                      # 顶部一条 no-data
    msk = remap_mask(raw)                        # 0..6 与 255
    img = np.stack([msk, msk, msk], axis=-1).astype(np.uint8)
    return Image.fromarray(img), raw, msk


def mismatch_ratio(img, msk):
    """统计「图像灰度 != 标签值」的有效像素占比。"""
    a = np.array(img)[..., 0].astype(np.int16)
    t = msk.astype(np.int16)
    valid = t != IGNORE_INDEX
    return float(((a != t) & valid).sum() / max(1, valid.sum()))


def check_geometry(cases, trials=30):
    pil, _, msk0 = make_pair()
    print("--- A. 几何对齐（30 次随机采样，取最差一次）---")
    fails = []
    for name, aug in cases:
        worst = 0.0
        for _ in range(trials):
            img, msk = _augment_train(pil.copy(), msk0.copy(), 512, aug)
            assert img.size == (512, 512), f"{name}: 输出尺寸 {img.size} != (512, 512)"
            assert msk.shape == (512, 512), f"{name}: 标签尺寸 {msk.shape}"
            assert set(np.unique(msk)) <= set(range(7)) | {IGNORE_INDEX}, \
                f"{name}: 标签出现越界值 {np.unique(msk)}"
            worst = max(worst, mismatch_ratio(img, msk))
        ok = worst <= TOL
        if not ok:
            fails.append(name)
        print(f"  [{'OK  ' if ok else 'FAIL'}] {name:<26} 不匹配 {worst * 100:6.3f}%")
    return fails


def check_color(trials=10):
    """色彩抖动只允许改图像，不允许动标签；用同种子对比保证几何完全一致。"""
    pil, _, msk0 = make_pair()
    print("--- B. 色彩抖动不影响标签（同种子对照）---")
    bad_mask = bad_image = 0
    for _ in range(trials):
        seed = random.randrange(10 ** 6)
        random.seed(seed)
        img_a, msk_a = _augment_train(pil.copy(), msk0.copy(), 512, GEO)
        random.seed(seed)
        img_b, msk_b = _augment_train(pil.copy(), msk0.copy(), 512, {**GEO, "color": 0.3})
        if not np.array_equal(msk_a, msk_b):
            bad_mask += 1
        if np.array_equal(np.array(img_a), np.array(img_b)):
            bad_image += 1          # 图像没变说明色彩抖动没生效
    ok = bad_mask == 0 and bad_image == 0
    print(f"  [{'OK  ' if ok else 'FAIL'}] 标签被改动 {bad_mask}/{trials} 次，"
          f"图像未变化 {bad_image}/{trials} 次")
    return [] if ok else ["color"]


def check_val():
    """验证分支：真实走一遍 LoveDA，反归一化后逐像素比对。"""
    with tempfile.TemporaryDirectory() as tmp:
        pil, raw, _ = make_pair()
        img_p, msk_p = os.path.join(tmp, "im.png"), os.path.join(tmp, "ms.png")
        pil.save(img_p)
        Image.fromarray(raw).save(msk_p)     # 存原始编码，走 LoveDA 的 remap 逻辑
        csv_p = os.path.join(tmp, "index.csv")
        with open(csv_p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "mask", "split"])
            w.writerow([img_p, msk_p, "val"])

        ds = LoveDA(csv_p, split="val", size=512, train=False)
        t, tgt = ds[0]
        px = ((t * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1))
              * 255.0).round().clamp(0, 255)[0].numpy().astype(np.int16)
        m = tgt.numpy().astype(np.int16)
        valid = m != IGNORE_INDEX
        ratio = float(((px != m) & valid).sum() / max(1, valid.sum()))
        ok = ratio <= TOL
        print("--- C. 验证分支（中心裁剪 + 归一化往返）---")
        print(f"  [{'OK  ' if ok else 'FAIL'}] center_crop 512            不匹配 {ratio * 100:6.3f}%")
        return [] if ok else ["val"]


def main():
    cases = [
        ("baseline（裁剪+翻转）", dict(DEFAULT_AUG)),
        ("+ 90°旋转", {**DEFAULT_AUG, "rot90": True}),
        ("+ 尺度抖动 0.8~1.25", {**DEFAULT_AUG, "scale": [0.8, 1.25]}),
        ("+ 小角度旋转 8°", {**DEFAULT_AUG, "rotate": 8.0}),
        ("E02 几何部分", dict(GEO)),
    ]
    fails = check_geometry(cases) + check_color() + check_val()
    print()
    if fails:
        print(f"失败项: {fails}")
        if "color" in fails:
            print("  -> 色彩抖动违反了「只改图像」的约束")
        else:
            print("  -> 图像与标签存在错位，检查 _augment_train 与验证分支的裁剪参数")
        sys.exit(1)
    print(f"全部通过：几何变换对图像与标签一致（阈值 {TOL * 100:.0f}%），色彩只作用于图像")


if __name__ == "__main__":
    main()
