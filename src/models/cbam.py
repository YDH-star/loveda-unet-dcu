"""CBAM：通道注意力 + 空间注意力（Woo et al., ECCV 2018）。

在本项目里插在 skip connection 上，位于 concat 之前 —— 让解码器在融合前
先对跳连特征做一次"哪些通道/哪些位置更重要"的加权。

参数量很小（r=16 时四个 skip 合计约 43.7k，占模型 0.18%），
所以它检验的是"注意力机制本身有用吗"，而不是"加了更多容量"。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """对通道维做全局池化，用共享 MLP 生成通道权重。"""

    def __init__(self, ch, reduction=16):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    """沿通道维取均值/最大值，用 7x7 卷积生成空间权重。"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(ch, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))
