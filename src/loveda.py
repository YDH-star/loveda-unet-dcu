"""LoveDA 数据集：训练时动态随机裁剪 + 增强，验证时固定中心裁剪。"""
import csv
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

IGNORE_INDEX = 255
NUM_CLASSES = 7
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def remap_mask(mask_arr: np.ndarray) -> np.ndarray:
    """LoveDA: 0=no-data, 1..7=类别 -> 0..6, no-data 置 255 交给 ignore_index。"""
    m = mask_arr.astype(np.uint8, copy=True)
    out = np.full_like(m, IGNORE_INDEX)
    valid = (m >= 1) & (m <= 7)
    out[valid] = m[valid] - 1
    return out


class LoveDA(Dataset):
    def __init__(self, index_csv, split="train", size=512, train=True):
        self.size = size
        self.train = train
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

        s = self.size
        w, h = img.size

        if self.train:
            # 随机裁剪；边上不足时先 pad
            if w < s or h < s:
                pad_w, pad_h = max(0, s - w), max(0, s - h)
                img = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)
                msk = np.pad(msk, ((0, pad_h), (0, pad_w)), constant_values=IGNORE_INDEX)
                w, h = img.size
            x = random.randint(0, w - s)
            y = random.randint(0, h - s)
            img = TF.crop(img, y, x, s, s)
            msk = msk[y:y + s, x:x + s]

            if random.random() < 0.5:
                img = TF.hflip(img); msk = np.ascontiguousarray(msk[:, ::-1])
            if random.random() < 0.5:
                img = TF.vflip(img); msk = np.ascontiguousarray(msk[::-1, :])
            k = random.randint(0, 3)
            if k:
                img = TF.rotate(img, 90 * k, expand=True)
                msk = np.ascontiguousarray(np.rot90(msk, k))
        else:
            # 验证：图像与标签必须用同一个裁剪区域，否则 loss 会退化为随机
            s_h, s_w = min(h, s), min(w, s)
            top, left = (h - s_h) // 2, (w - s_w) // 2
            img = TF.crop(img, top, left, s_h, s_w)
            msk = msk[top:top + s_h, left:left + s_w]

        img = TF.normalize(TF.to_tensor(img), MEAN, STD)
        return img, torch.from_numpy(msk.astype(np.int64))


def build_loader(index_csv, split, size, batch_size, num_workers, train):
    ds = LoveDA(index_csv, split=split, size=size, train=train)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train,
        persistent_workers=num_workers > 0,
    )
