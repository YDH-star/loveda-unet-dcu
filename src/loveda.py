"""LoveDA 数据集：训练时动态增强，验证时固定中心裁剪。

增强强度由 aug 字典控制，默认值与 baseline 完全一致（仅裁剪 / 翻转 / 90° 旋转）。
所有几何变换对图像和标签施加同一组参数，保证像素级对齐 —— 这是本项目踩过的坑。
"""
import csv
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

IGNORE_INDEX = 255
NUM_CLASSES = 7
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# baseline 行为：只做裁剪 + 翻转 + 90° 旋转
DEFAULT_AUG = {
    "hflip": 0.5,           # 水平翻转概率
    "vflip": 0.5,           # 垂直翻转概率
    "rot90": True,          # 是否随机 90° 整数倍旋转
    "scale": [1.0, 1.0],    # 缩放抖动区间，[1.0, 1.0] 表示关闭
    "rotate": 0.0,          # 小角度旋转上限（度），0 表示关闭
    "rotate_p": 0.3,        # 小角度旋转触发概率
    "color": 0.0,           # ColorJitter 强度，0 表示关闭
}


def remap_mask(mask_arr: np.ndarray) -> np.ndarray:
    """LoveDA: 0=no-data, 1..7=类别 -> 0..6, no-data 置 255 交给 ignore_index。"""
    m = mask_arr.astype(np.uint8, copy=True)
    out = np.full_like(m, IGNORE_INDEX)
    valid = (m >= 1) & (m <= 7)
    out[valid] = m[valid] - 1
    return out


def _augment_train(img, msk, size, aug):
    """对 PIL 图像与 numpy 标签施加同一组几何变换。

    顺序：缩放抖动 -> pad -> 随机裁剪 -> 翻转 -> 90°旋转 -> 小角度旋转 -> 色彩抖动。
    几何变换全部共用同一组随机参数；色彩抖动只作用于图像。
    """
    w, h = img.size

    # 1) 尺度抖动：图像双线性、标签最近邻，共用同一缩放因子
    lo, hi = aug["scale"]
    if hi > lo or abs(lo - 1.0) > 1e-6:
        f = random.uniform(lo, hi)
        if abs(f - 1.0) > 1e-6:
            nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
            img = TF.resize(img, [nh, nw], interpolation=T.InterpolationMode.BILINEAR)
            msk = np.array(Image.fromarray(msk).resize((nw, nh), resample=Image.NEAREST))
            w, h = nw, nh

    # 2) 裁剪窗口超出图像时先 pad，标签用 IGNORE_INDEX 填充
    if w < size or h < size:
        pad_w, pad_h = max(0, size - w), max(0, size - h)
        img = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)
        msk = np.pad(msk, ((0, pad_h), (0, pad_w)), constant_values=IGNORE_INDEX)
        w, h = img.size

    # 3) 随机裁剪
    x = random.randint(0, w - size)
    y = random.randint(0, h - size)
    img = TF.crop(img, y, x, size, size)
    msk = msk[y:y + size, x:x + size]

    # 4) 翻转
    if random.random() < aug["hflip"]:
        img = TF.hflip(img)
        msk = np.ascontiguousarray(msk[:, ::-1])
    if random.random() < aug["vflip"]:
        img = TF.vflip(img)
        msk = np.ascontiguousarray(msk[::-1, :])

    # 5) 90° 整数倍旋转（遥感影像无固定朝向）
    if aug["rot90"]:
        k = random.randint(0, 3)
        if k:
            img = TF.rotate(img, 90 * k, expand=True)
            msk = np.ascontiguousarray(np.rot90(msk, k))

    # 6) 小角度旋转：标签填充 IGNORE_INDEX，避免把边缘伪影当成监督信号
    ang = aug.get("rotate", 0.0)
    if ang and random.random() < aug.get("rotate_p", 0.3):
        a = random.uniform(-ang, ang)
        img = TF.rotate(img, a, interpolation=T.InterpolationMode.BILINEAR, fill=0)
        m = Image.fromarray(msk).rotate(a, resample=Image.NEAREST, fillcolor=IGNORE_INDEX)
        msk = np.array(m)

    # 7) 色彩抖动：只改外观，不动标签
    c = aug.get("color", 0.0)
    if c:
        img = T.ColorJitter(brightness=c, contrast=c, saturation=c, hue=c * 0.1)(img)

    return img, msk


class LoveDA(Dataset):
    def __init__(self, index_csv, split="train", size=512, train=True, aug=None):
        self.size = size
        self.train = train
        self.aug = {**DEFAULT_AUG, **(aug or {})}
        self.items = []
        with open(index_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.items.append((row["image"], row["mask"]))
        if not self.items:
            raise RuntimeError(f"{index_csv} 里没有 split={split} 的样本")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_path, msk_path = self.items[i]
        img = Image.open(img_path).convert("RGB")
        msk = remap_mask(np.array(Image.open(msk_path), dtype=np.uint8))

        if self.train:
            img, msk = _augment_train(img, msk, self.size, self.aug)
        else:
            # 验证：图像与标签必须用同一个裁剪区域，否则 loss 会退化为随机
            w, h = img.size
            s_h, s_w = min(h, self.size), min(w, self.size)
            top, left = (h - s_h) // 2, (w - s_w) // 2
            img = TF.crop(img, top, left, s_h, s_w)
            msk = msk[top:top + s_h, left:left + s_w]

        img = TF.normalize(TF.to_tensor(img), MEAN, STD)
        return img, torch.from_numpy(msk.astype(np.int64))


def build_loader(index_csv, split, size, batch_size, num_workers, train, aug=None):
    ds = LoveDA(index_csv, split=split, size=size, train=train, aug=aug)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train,
        persistent_workers=num_workers > 0,
    )
