"""U-Net + ResNet34 编码器（手写实现，不依赖 smp）。

编码器用 torchvision resnet34，支持离线加载 ImageNet 权重。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .cbam import CBAM


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNetResNet34(nn.Module):
    """输入 512x512 -> 输出 512x512 x num_classes

    下采样路径: stem(/2, 64) -> pool(/4) -> layer1(/4,64) -> layer2(/8,128)
                -> layer3(/16,256) -> layer4(/32,512)
    """

    # 常见的外层包装前缀，加载时自动剥离
    _PREFIXES = ("resnet.", "model.", "module.", "backbone.", "encoder.")

    @classmethod
    def _strip_prefix(cls, sd):
        """权重可能来自检测/分割框架，键名带 resnet. / model. 之类的前缀。
        strict=False 不会报错但会静默跳过，导致预训练权重形同虚设，所以这里显式处理。
        """
        for p in cls._PREFIXES:
            if any(k.startswith(p) for k in sd):
                sd = {k[len(p):] if k.startswith(p) else k: v for k, v in sd.items()}
        return sd

    def __init__(self, num_classes=7, pretrained_path=None, use_attention=False):
        super().__init__()
        r = torchvision.models.resnet34(weights=None)
        if pretrained_path:
            sd = torch.load(pretrained_path, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            sd = self._strip_prefix(sd)
            missing, unexpected = r.load_state_dict(sd, strict=False)
            print(f"[encoder] 加载预训练权重: missing={len(missing)} unexpected={len(unexpected)}")
            if missing:
                print(f"[encoder] missing 前5项: {missing[:5]}")
                print("[encoder] 警告：预训练权重未完全加载，编码器部分可能是随机初始化")
            if unexpected:
                print(f"[encoder] unexpected 前5项: {unexpected[:5]}")
        else:
            print("[encoder] 从零初始化（未提供预训练权重）")

        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layer1, self.layer2 = r.layer1, r.layer2
        self.layer3, self.layer4 = r.layer3, r.layer4

        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 64)
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

        # 可选：在 skip connection 上做 CBAM（concat 之前）
        self.use_attention = use_attention
        if use_attention:
            self.attn0 = CBAM(64)     # s0: /2
            self.attn1 = CBAM(64)     # s1: /4
            self.attn2 = CBAM(128)    # s2: /8
            self.attn3 = CBAM(256)    # s3: /16

    def forward(self, x):
        s0 = self.stem(x)                 # /2,  64
        x = self.pool(s0)                 # /4
        s1 = self.layer1(x)               # /4,  64
        s2 = self.layer2(s1)              # /8,  128
        s3 = self.layer3(s2)              # /16, 256
        s4 = self.layer4(s3)              # /32, 512

        if self.use_attention:
            s0, s1, s2, s3 = self.attn0(s0), self.attn1(s1), self.attn2(s2), self.attn3(s3)

        x = self.up4(s4, s3)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, s0)
        x = self.final_up(x)
        return self.head(x)


def build_model(num_classes=7, pretrained_path=None, use_attention=False):
    return UNetResNet34(num_classes=num_classes, pretrained_path=pretrained_path,
                        use_attention=use_attention)


if __name__ == "__main__":
    import os
    # 自检时自动找预训练权重（相对本文件定位，不受启动目录影响）
    ck = os.path.normpath(os.path.join(os.path.dirname(__file__), "../../ckpt/pretrained/resnet34-b627a593.pth"))
    m = build_model(pretrained_path=ck if os.path.exists(ck) else None)
    if not os.path.exists(ck):
        print(f"[warn] 未找到权重: {ck}")
    x = torch.randn(2, 3, 512, 512)
    y = m(x)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"input {tuple(x.shape)} -> output {tuple(y.shape)} | params {n:.2f}M")
