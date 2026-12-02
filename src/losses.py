"""损失函数：CrossEntropy / Dice / 混合。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes=7, ignore_index=255, smooth=1.0):
        super().__init__()
        self.n = num_classes
        self.ignore = ignore_index
        self.smooth = smooth

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1)
        valid = (target != self.ignore).unsqueeze(1).float()   # (B,1,H,W)
        tgt = target.clone()
        tgt[tgt == self.ignore] = 0
        onehot = F.one_hot(tgt, self.n).permute(0, 3, 1, 2).float()  # (B,C,H,W)
        onehot = onehot * valid

        dims = (0, 2, 3)
        inter = (probs * onehot * valid).sum(dims)
        union = (probs * valid).sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """CE + Dice，按 ce_weight / dice_weight 加权。"""

    def __init__(self, num_classes=7, ignore_index=255, ce_weight=1.0, dice_weight=1.0,
                 ce_weight_vec=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=ce_weight_vec)
        self.dice = DiceLoss(num_classes, ignore_index)
        self.cw = ce_weight
        self.dw = dice_weight

    def forward(self, logits, target):
        loss = 0.0
        if self.cw:
            loss = loss + self.cw * self.ce(logits, target)
        if self.dw:
            loss = loss + self.dw * self.dice(logits, target)
        return loss


def build_loss(name="ce", num_classes=7, ignore_index=255, class_weights=None):
    """class_weights: 长度 num_classes 的 list，用于缓解类别先验偏置。

    本项目验证集上非背景类平均有 32.6% 的像素被判成 background（见 experiments.md
    「错误结构」一节），属于一边倒的类别偏置，适合用加权 CE 纠正。
    """
    w = None
    if class_weights is not None:
        w = torch.tensor(class_weights, dtype=torch.float32)

    if name == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index, weight=w)
    if name == "ce_dice":
        return CombinedLoss(num_classes, ignore_index, 1.0, 1.0, ce_weight_vec=w)
    if name == "dice":
        return DiceLoss(num_classes, ignore_index)
    raise ValueError(f"unknown loss: {name}")
