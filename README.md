# 基于海光 DCU 的遥感影像语义分割（U-Net）

在国产海光 DCU（Z100L / gfx906，DTK 24.04）上完成 LoveDA 遥感语义分割的全流程训练与推理优化。

<!-- 结果表格：Stage 3 结束后回填，这是 README 第一屏最重要的内容 -->
| 指标 | Baseline | Final | 变化 |
|---|---|---|---|
| mIoU | _待填_ | _待填_ | _待填_ |
| mAcc | _待填_ | _待填_ | _待填_ |
| 训练吞吐 | _待填_ img/s | _待填_ img/s | _待填_ |
| 推理延迟 | _待填_ ms | _待填_ ms | _待填_ |

![预测可视化](report/figs/pred_compare.png)
<!-- 上面这张图放"原图 / GT / baseline / final"四联图，放第一屏最有说服力 -->

---

## 项目背景

遥感语义分割有两个绕不开的难点：

1. **单张影像极大**（LoveDA 是 1024×1024，实际业务常见上万像素），必须切片训练再拼接推理
2. **类别极度不平衡**（道路、建筑像素占比远低于背景），普通交叉熵会让模型"躺平"

本项目在国产加速卡上把这两件事做通，并做了系统性的性能优化。

## 环境

| 项 | 版本 / 值 |
|---|---|
| 加速卡 | 海光 DCU Z100L 16GB（`gfx906:sramecc-:xnack-`） |
| 工具链 | DTK 24.04.2（HIP 5.7.24311） |
| 框架 | PyTorch 2.3.0+das / torchvision 0.18.1+das |
| Python | 3.11 |
| 平台 | SCNet 国家超算互联网 · 华东一区【昆山】 · 8 核 / 27.9 GB |
| 网络 | 完全隔离（无外网，依赖离线权重 + 本地数据） |

> 环境限制说明：容器无外网，`albumentations` / `lmdb` / `tensorboard` 均不可安装。
> 增强用 `torchvision.transforms` 手写，数据用原图动态裁剪，日志用 csv + matplotlib。
> 这反过来构成了后续「数据管线优化」的对比基线。

## 目录结构

```
unet/
├── train.py                 # 训练入口（AMP / 断点续训 / per-class IoU）
├── configs/
│   └── baseline.yaml        # baseline 配置（干净，不含技巧）
├── src/
│   ├── loveda.py            # Dataset：1024 原图动态裁剪 512 + 翻转 + 90°旋转
│   ├── models/unet.py       # 手写 U-Net + ResNet34 编码器
│   ├── losses.py            # CE / Dice / Combined
│   └── metrics.py           # 混淆矩阵累积计算 mIoU / mAcc
├── tools/
│   └── prepare_data.py      # 扫描数据集，生成 index.csv + 类别分布
├── data/                    # 数据集（不入库）
├── ckpt/                    # 权重（不入库）
├── logs/                    # 训练日志 csv（不入库）
├── report/                  # 报告与图表
└── experiments.md           # 实验台账（每次实验一行）
```

## 数据准备

LoveDA（NeurIPS 2021 D&B），7 类地物，0.3m 分辨率：

| 划分 | 样本数 | 结构 |
|---|---|---|
| Train | 2523 | 扁平 `images_png/` `masks_png/` |
| Val | 1669 | 标准 `Val/Urban/` `Val/Rural/` |

> 标签：`0` = no-data（忽略），`1~7` = background/building/road/water/barren/forest/agriculture
> 训练时重映射为 `0~6`，no-data 置 `255` 交给 `ignore_index`

```bash
# 解压（Train 是扁平结构，需要套一层 All）
mkdir -p data/LoveDA/Train/All
python -m zipfile -e data/Train.zip data/LoveDA/Train/All
python -m zipfile -e data/Val.zip    data/LoveDA

# 建索引 + 类别分布统计
python tools/prepare_data.py --data-root data/LoveDA --out-root data
```

## 训练

```bash
# baseline
python train.py --config configs/baseline.yaml

# 断点续训（72h 实例限制，必用）
python train.py --config configs/baseline.yaml --resume ckpt/last.pth

# 冒烟测试（验证流程通不通）
python train.py --config configs/baseline.yaml --override epochs=1,batch_size=2
```

## 权重说明

编码器预训练权重 `resnet34-b627a593.pth`（83MB）需离线放置于 `ckpt/pretrained/`。
由于训练环境无外网，权重需从本地传入。

## 关键设计决策

| 决策 | 原因 |
|---|---|
| 不预切片，用原图动态裁剪 | 零预处理开销、更好的增强随机性；把「预打包」留作 Stage 3 的优化项 |
| 手写 U-Net 而非用 smp | 环境装不了 smp；手写也便于后续替换模块做消融 |
| 混淆矩阵累积而非逐 batch 平均 | 逐 batch 平均对不平衡类别有偏，累积才是标准口径 |
| checkpoint 存 AMP scaler | 不存的话恢复训练后 loss 会跳变 |

## 实验记录

见 [experiments.md](experiments.md)。

## 踩坑记录

见 [report/pitfalls.md](report/pitfalls.md)（待补）。
