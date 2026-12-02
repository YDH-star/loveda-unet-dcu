# LoveDA U-Net · 海光 DCU 遥感语义分割

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3.0%2Bdas-EE4C2C?logo=pytorch&logoColor=white)
![DCU](https://img.shields.io/badge/Hygon%20DCU-gfx906-1D9E75)
![DTK](https://img.shields.io/badge/DTK-24.04.2-534AB7)
![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-BA7517)
![License](https://img.shields.io/badge/License-MIT-888780)

在国产海光 DCU（Z100L / gfx906 / DTK 24.04）上从零实现 U-Net，完成 LoveDA 遥感语义分割的训练、评测与性能优化。

![流程与优化作用点](docs/figs/pipeline.svg)

上图按编号 1→12 走完整条链路，彩色标注是每处改动**真正起作用的环节**：
数据侧（worker 数）、DCU 算力侧（AMP）、**主机 CPU 侧**（训练循环）、精度侧（加权损失与 TTA）。

> DCU 只负责矩阵运算。「CPU 侧」指的是真实存在的三块工作：12 个 worker 的 PNG 解码与增强、
> 训练循环的记账、每次迭代 25 MB 的设备间搬运 —— AMP 单独只有 +1.4%，正是因为卡在这里。

---

## 结果

| 指标 | Baseline | Optimized | Optimized + TTA |
|---|---|---|---|
| **mIoU** | 0.5128 | 0.5272 | **0.5375** |
| mAcc（各类召回率均值） | 0.6342 | 0.6868 | **0.6908** |
| 训练吞吐 | 30.8 img/s | **52.2 img/s** | 同左 |
| 单轮耗时 | 138.7 s | **70.4 s** | 同左 |
| 推理延迟 | 34.0 ms/img | 13.1 ms/img | 48.6 ms/img |
| 显存峰值 | 2.50 GB | **1.50 GB** | 1.50 GB |

- **Optimized** 配置：`configs/e01_weighted.yaml` = `num_workers=12` + AMP fp16 + 训练循环优化
  **+ 类别加权 CE**。吞吐 **1.70x**、单轮耗时 **1.97x**、显存 −40%，精度 **+1.44 pt**。
  （吞吐均为多轮中位数：baseline 30.8、final 52.2；训练日志里的 34 轮均值为 30.4。）
- **TTA** 仅作用于推理（D4 群 8 视角，softmax 平均），不改权重、不参与训练，
  再 **+1.03 pt**，代价是推理耗时 2.64x。

**Per-class IoU**

| | background | building | road | water | barren | forest | agriculture |
|---|---|---|---|---|---|---|---|
| Baseline | 0.534 | 0.623 | 0.507 | 0.630 | 0.361 | **0.434** | 0.500 |
| Optimized | 0.526 | 0.633 | 0.540 | 0.687 | 0.345 | 0.431 | 0.528 |
| + TTA | 0.536 | **0.648** | **0.553** | **0.702** | 0.361 | 0.429 | **0.534** |

类别加权把 background 让出 1.6 pt，换回 road **+3.3**、forest +2.2、agriculture +2.2 ——
这正是针对「32.6% 的地物被吞成背景」这一误差结构的直接回应（见下方「效果」）。

![最终配置与 baseline 对比](docs/figs/final_vs_baseline.png)

**收敛形态**（三条线分别对应三件事）：
**蓝线（只做性能优化）与灰线（baseline）几乎完全重合** —— AMP 与循环改动不碰梯度，只改变"跑多快"。
**红线（再加类别加权 CE）从第 0 轮起就更高**：mIoU 对每类等权，压掉背景先验后小类立刻受益
（ep0 为 0.323 vs 0.207，ep10 附近交汇，之后稳定高出 2～4 pt）。
Baseline 在 ep23 见顶后进入平台期（ep24~ep33 全部落在 0.456～0.497），故提前停止；
最终配置跑满 40 轮，ep32 达到 0.5272，其后在 0.507～0.520 之间震荡。

> **指标口径声明**
>
> 1. 表中 mIoU 取自各自最优轮次（baseline 从 34 轮、其余从 40 轮中挑最优）。单轮 mIoU 的波动约 ±1 pt，
>    因此配置间差异若小于该量级，只能判为「无显著差异」而非「提升」。
> 2. `mAcc` 是**各类召回率的宏平均**，不是像素准确率；召回率恒 ≥ IoU，故 `mAcc > mIoU` 属数学必然。
> 3. TTA 的 +1.03 pt 不含额外选择性偏差（权重未变、变换集预先固定），但与基础权重共享同一 checkpoint 的挑选偏差。
> 4. 项目无独立测试集，实际泛化性能可能略低于此值。
> 5. AMP 下 CE 在 fp16 中计算，`val_loss` 与 fp32 不完全可比，故未列入对照。
> 6. 参考：LoveDA 论文（NeurIPS 2021 D&B）中 U-Net 的 mIoU 为 0.4437。本项目使用 ImageNet 预训练编码器。

**不同统计口径下的 mIoU**（为什么不能只看 best）

| 配置 | best | top-5 均值 | 中位数 |
|---|---|---|---|
| Baseline | 0.5128 | 0.5013 | 0.4734 |
| Stage 3 优化（amp，未加权） | 0.5197 | 0.5040 | 0.4861 |
| **+ 类别加权 CE（采纳）** | **0.5272** | **0.5216** | **0.5053** |
| + TTA | **0.5375** | — | — |
| *（参考）增强加强* | *0.5146* | *0.5102* | *0.4876* |
| *（参考）CBAM 注意力* | *0.5094* | *0.5067* | *0.4853* |

加权 CE 的优势**不是单点峰值**：它的最高五轮是 0.5272 / 0.5216 / 0.5200 / 0.5199 / 0.5193，
连续五轮都在 0.519 以上；相比之下，未加权版本的 0.5197 是单点突出（次高 0.5055）。
按 top-5 均值算，加权版本比未加权高 **+1.76 pt**，也高于增强加强（0.5102）。

**已完成的消融**：类别加权 CE（E01'）**采纳**，+1.76 pt 且零吞吐代价；数据增强加强（E02）
精度不差但吞吐 −33%，不采纳；CBAM 注意力（E03）精度无差异、吞吐 −18.6%，不采纳；
channels_last 实测 −3.3%，排除；预切片评估后放弃。
完整记录与判据见 [experiments.md](experiments.md)，性能细节见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)。

---

## 效果

![预测抽样](docs/figs/pred_grid.png)

四列分别是**原图 / 标注 / 预测 / 错误图**（白色=正确，红色=错误，深灰=no-data 不计分）。
样本按「含 ≥3 类」筛选后均匀抽取 —— LoveDA 验证集里只有 **469/1669（28%）** 的图满足这一条件，
其余是 1～2 类的均匀地块。

五行结果刻意保留了不同质量层次，**包括一次明显失败**：

| 行 | 场景 | mIoU | 像素acc | 观察 |
|---|---|---|---|---|
| #0 | 村落 / 道路 / 水体 | 0.561 | 0.725 | 边界偶有偏差，结构完整 |
| **#471** | **采石场** | **0.091** | 0.298 | **明显失败**：整体判成 barren / 背景 |
| #885 | 均匀地块 + 零星建筑 | 0.384 | **0.968** | 像素准确率 97% 却 mIoU 仅 0.384 |
| #1278 | 工业区 | 0.600 | 0.815 | 最好的一张 |
| #1668 | 农田 + 林带 | 0.395 | 0.587 | agriculture 与 forest/barren 互混 |

**#885 这一行说明为什么不能只看像素准确率**：图里 97% 是背景，把背景判对就能拿到 0.968，
而真正的目标（零星建筑）只对了一半。这是本项目始终以 mIoU 为主指标的实证。

**#471 这一行是最薄弱处的证据**：采石场的裸岩纹理与训练集里的 barren 相似，
模型把整片区域判成了 barren / 背景。这类与训练分布差异大的场景是主要失分来源。

![混淆矩阵](docs/figs/confusion.png)

**误差的主要形态是「地物被吞成背景」** —— 而这张图正好记录了**加权 CE 生效前后的对比**：

| GT 类 | 加权前 → background | **加权后 → background** | 判对（前 → 后） |
|---|---|---|---|
| building | 18.8% | **10.5%** | 79.7 → 87.6 |
| road | 38.3% | **25.8%** | 56.9 → 67.2 |
| water | 18.0% | **13.8%** | 76.6 → 78.8 |
| barren | 44.1% | **31.4%** | 43.2 → 48.4 |
| forest | 37.7% | **28.2%** | 57.4 → 64.4 |
| agriculture | 38.9% | **34.3%** | 53.0 → 56.9 |
| **非背景类平均** | **32.6%** | **24.0%** | — |
| *background 自身判对* | *86.1%* | *77.4%* | — |

**背景让出 8.7 pt 召回，被吞像素减少 8.6 pt —— 几乎 1:1 交换。** 这是类别权重起作用的直接证据：
它没有提升模型的表征能力，只是把决策边界从"倾向于判背景"推回到中性位置。

代价与收益同源：background 的 IoU 从 0.542 掉到 0.526，换来 road +3.3、forest +2.2、agriculture +2.2。

> **指标定义**：表格中的 `mAcc` 是**各类召回率的宏平均**（`tp_i / 该 GT 类总像素`，再按类平均），
> **不是像素准确率**。注意召回率恒 ≥ IoU，所以 `mAcc > mIoU` 是数学必然，不能拿它论证任何事。
>
> 方法论：mIoU 告诉你「差多少」，混淆矩阵才告诉你「差在哪」。

---

## 性能优化

![优化瀑布图](docs/figs/waterfall.png)

四档改动的机制与实测收益：

| 档 | 改动 | 收益 | 机制 |
|---|---|---|---|
| 1 | workers 4 → 8 | +4.5 img/s | 并发掩盖网络存储的小文件读延迟（单 worker 每样本 131 ms，其中约 100 ms 是 IO 等待） |
| 2 | AMP fp16 | +5.3 img/s | 算力上限 43.8 → 54.4，显存 2.50 → 1.49 GB；实测只有 1.24～1.41 倍（理论 2 倍），因解码器多为访存受限算子 |
| 3 | 训练循环去同步 | +6.7 img/s | 每迭代省掉 25 MB 的 GPU→CPU 搬运 —— 原本在算一个从不被打印的训练集 mIoU |
| 4 | workers 8 → 12 | 训练吞吐持平 | 训练侧已饱和，但验证阶段 IO 仍受益，整轮再快 8% |

> **图为什么分两栏**：左栏是**单轮口径**（冷启动，每档一次整轮），各台阶口径统一、可比；
> 右栏是**多轮稳态**（40 轮中位数）。数据集 4 GB 会在第 1 轮后全部驻留页缓存，
> 因此单轮测量会低估真实吞吐约 17%（44.4 → 52.2）。
> 两者不能混算 —— 把 44.9 接到 52.2 会把缓存效应伪装成优化收益。

**已排除的候选**：`channels_last` 实测 −3.3%；预切片评估后放弃（训练侧已非瓶颈，
验证侧天花板仅 12%，且会破坏 1024→512 随机裁剪这一最强增强）。
详见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)。

---

## 环境

| 项 | 版本 / 值 |
|---|---|
| 加速卡 | 海光 DCU Z100L 16 GB（`gfx906:sramecc-:xnack-`） |
| 工具链 | DTK 24.04.2（HIP 5.7.24311） |
| 框架 | PyTorch 2.3.0+das / torchvision 0.18.1+das |
| Python | 3.11 |
| 平台 | SCNet 国家超算互联网 · 华东一区【昆山】· 8 核 / 27.9 GB |

**约束说明**：训练环境外网需走代理，`albumentations` / `lmdb` / `tensorboard` 均未安装。
增强用 `torchvision.transforms` 手写（图 8 种几何变换对图像与标签严格对齐，有自检脚本
`tools/check_aug.py` 保证），日志用 CSV + matplotlib。
这些限制没有影响任何结论 —— 唯一受影响的候选是「预切片」，而它评估后本来就被否决了。

---

## 快速开始

### 1. 数据准备

```bash
# 下载（约 6 GB，推荐 HF 镜像，实测比 Zenodo 官方快 35 倍）
curl -L -o data/Train.zip "https://hf-mirror.com/datasets/Xiazhiqi2002/loveda_train/resolve/main/loveda_train.zip"
curl -L -o data/Val.zip   "https://hf-mirror.com/datasets/licheng03/loveda/resolve/main/Val.zip"

# 解压（Train 为扁平结构，需套一层 All 以匹配目录约定）
mkdir -p data/LoveDA/Train/All
python -m zipfile -e data/Train.zip data/LoveDA/Train/All
python -m zipfile -e data/Val.zip    data/LoveDA

# 生成索引与类别分布统计
python tools/prepare_data.py --data-root data/LoveDA --out-root data
```

产出：`data/index.csv`（4191 条）、`data/class_dist.csv`

### 2. 预训练权重

编码器使用 ImageNet ResNet34 权重，离线放置于 `ckpt/pretrained/resnet34-b627a593.pth`。

```bash
curl -L -o ckpt/pretrained/resnet34-b627a593.pth \
  "https://download.pytorch.org/models/resnet34-b627a593.pth"
```

> 若权重来自第三方镜像、键名带 `resnet.` / `model.` 等前缀，代码会自动剥离并打印 `missing` 数。
> **务必确认 `missing=0`** —— `load_state_dict(strict=False)` 不会因键名不匹配而报错，预训练会静默失效。

### 3. 训练

```bash
# 完整训练
python train.py --config configs/baseline.yaml

# 断点续训（实例有 72h 上限，必备）
python train.py --config configs/baseline.yaml --resume ckpt/last.pth

# 冒烟测试（验证链路是否通）
python train.py --config configs/baseline.yaml --override epochs=1,batch_size=2

# 参数覆盖
python train.py --config configs/baseline.yaml --override batch_size=6,loss=ce_dice
```

---

## 项目结构

```
unet/
├── train.py                  训练入口（AMP / 断点续训 / per-class IoU / 吞吐统计）
├── configs/
│   ├── baseline.yaml         基线：纯 CE、fp32、4 workers
│   ├── final_amp.yaml        Stage 3 配置：nw12 + AMP + 循环优化
│   ├── e01_weighted.yaml     ★ 最终采纳配置：上一行 + 类别加权 CE
│   ├── e02_aug.yaml          E02 增强加强（未采纳）
│   └── e03_cbam.yaml         E03 CBAM 注意力（未采纳）
├── src/
│   ├── loveda.py             Dataset：1024 原图动态裁剪 512 + 几何增强（与标签严格对齐）
│   ├── models/unet.py        手写 U-Net + ResNet34 编码器（可选 use_attention）
│   ├── models/cbam.py        CBAM 通道/空间注意力
│   ├── losses.py             CE / Dice / Combined，支持类别权重
│   └── metrics.py            混淆矩阵累积，mIoU / mAcc / per-class
├── tools/
│   ├── prepare_data.py       索引生成 + 类别分布统计
│   ├── check_aug.py          增强对齐自检（图像与标签是否像素级一致）
│   ├── plot_curve.py         训练曲线（本地运行，需 matplotlib）
│   ├── compare_runs.py       两次/三次训练曲线对比
│   ├── plot_waterfall.py     优化瀑布图 + 每轮耗时分解
│   ├── plot_pipeline.py      流程示意图（输出矢量 SVG）
│   ├── visualize.py          预测抽样四联图 + 混淆矩阵
│   ├── eval_tta.py           TTA 评测（D4 八视角 / 多尺度）
│   ├── bench_compute.py      纯算力上限（不含数据加载）
│   ├── bench_loader.py       DataLoader 吞吐 vs workers
│   ├── bench_e2e.py          端到端吞吐（可切 AMP / channels_last）
│   ├── bench_loop.py         训练循环开销的开关对照实验
│   └── export_onnx.py        ONNX 导出 + 数值一致性验证（⚠️ 见 5.4，主环境勿装 onnx）
├── docs/
│   ├── REPORT.md             技术报告（6 章）
│   ├── PERFORMANCE.md        性能基准与优化记录
│   └── figs/                 6 张图（1 张矢量流程图 + 5 张数据图）
├── experiments.md            实验记录：假设 → 判据 → 结果 → 结论
└── data/ ckpt/ logs/         （不入库）
```

---

## 关键实现

### U-Net 结构

编码器复用 `torchvision.resnet34` 的五个阶段，解码器为四层 `ConvTranspose2d + skip concat`：

```
输入 512x512x3
  stem(/2, 64) -------------------------+
  maxpool(/4)                           |
  layer1(/4, 64) ------------+          |
  layer2(/8, 128) -----+     |          |
  layer3(/16, 256) --+ |     |          |
  layer4(/32, 512)   | |     |          |
    up4 -> cat(s3)   | |     |          |
    up3 -> cat(s2) --+ |     |          |
    up2 -> cat(s1) ----+     |          |
    up1 -> cat(s0) ----------+          |
    final_up(/1) -> 1x1 head -> 512x512x7
```

参数量 24.43 M。

### 标签编码

LoveDA 原始标签 `0 = no-data`、`1～7 = 七类地物`，训练时重映射为：

| 原值 | 新值 |
|---|---|
| 0（no-data） | **255**（`ignore_index`，不参与 loss 与梯度） |
| 1～7 | **0～6**（连续类 id，`num_classes=7`） |

这样做保证模型输出通道数语义正确（7 类就 7 通道），且 `255` 与合法类 id 绝不冲突。

### 评测口径

使用**全局混淆矩阵累积**而非逐 batch 平均：

```python
idx = t * C + p
metric.mat += np.bincount(idx, minlength=C**2).reshape(C, C)
iou = tp / (tp + fp + fn)   # 最后统一算一次
```

逐 batch 平均会让小 batch 和小目标被过度加权，与论文口径不一致，导致指标虚高。

### 类别加权损失

混淆矩阵显示非背景类平均 **32.6%** 的像素被判成 background —— 一边倒的类别先验偏置。
用 `sqrt(1/占比)` 归一化后的权重纠正（用 sqrt 而非纯逆频率，避免把背景压得过狠）：

| | bg | bld | road | water | barren | forest | agri |
|---|---|---|---|---|---|---|---|
| 训练集占比 | .358 | .111 | .053 | .064 | .052 | .161 | .202 |
| 权重 | **0.530** | 0.953 | 1.381 | 1.254 | 1.387 | 0.791 | 0.705 |

**效果**：top-5 mIoU 0.5040 → **0.5216**，吞吐完全不变（只改损失计算，不碰前向反向）。
代价与收益同源：background IoU −1.6，换来 road +3.3、forest +2.2、agriculture +2.2。

### TTA（仅推理）

D4 群的 8 种变换（90°×k 旋转 × 水平翻转）各前向一次，把输出**逆变换回原坐标系**后
对 softmax 概率取平均。这组变换与训练增强同源，模型对其近似等变。

**效果**：0.5272 → **0.5375**（+1.03 pt），推理 13.1 → 48.6 ms/img。
8 视角只花 2.64x 时间而非 8x —— 数据只读一次，乘上去的只有前向计算。

---

## 已知问题与修复

### 验证集裁剪错位（已修复）

**现象**：`train_loss` 正常下降但 `val_loss` 达 2.2，mIoU 卡在 0.19。

**诊断**：7 类分类的随机 CE 下界为 ln(7) = 1.946。观测值 2.2 **超过该下界**，说明评估数据本身有问题 —— 正常模型不可能比随机猜测更差。

**根因**：验证分支中图像与标签用了不同的裁剪区域：

```python
img = TF.center_crop(img, [512, 512])   # 中心
msk = msk[:512, :512]                   # 左上角 <- 错开 256 像素
```

**修复**：统一使用同一组 `(top, left)` 偏移。

**效果**：同一份 epoch 24 权重重新评测，mIoU 从 0.1861 -> **0.4861**，val_loss 从 2.15 -> 1.075。
修复前该轮次的指标全部作废，修复后重新训练得到上文 baseline。

> 教训：图像与标签的任何几何变换必须共用同一组参数；`ln(num_classes)` 是判断评测是否失效的硬下界。

![训练曲线](docs/figs/training_curve.png)

图中虚线即 `ln(7) = 1.946` 的随机猜测下界 —— 就是靠它发现「模型比随机还差」这个不可能的观测，
才回头去查评测代码。修复后曲线（见上方结果区）的 val_loss 始终在 1.0 附近。

### 权重前缀导致的静默失效（已规避）

`load_state_dict(strict=False)` 不会因为键名不匹配而报错。若权重来自检测/分割框架、键名带
`resnet.` / `model.` 前缀，预训练会**静默失效**，模型等于从零训练，但指标照样在涨。

处理方式是显式剥离前缀并打印 `missing` 数，**必须确认 `missing=0`**。

### 配置键读错导致的开关失效（已修复）

`channels_last` 在配置里写在 `model:` 段，而 `train.py` 从 `train:` 段读取 —— 结果是
**开关打开也不生效，且不报任何错**。这个 bug 是在准备 channels_last 实验时发现的；
若不修，实验会得出「channels_last 无效」的假结论。

### 装 ONNX 把底层环境打坏（已回退）

执行 `pip install onnx onnxruntime` 时，pip 顺手把 `numpy` 1.24.3 → 2.4.6、
`protobuf` 5.28.2 → 7.36.2。而 `torch 2.3.0+das` 是按旧 ABI 编译的定制包。

**报错位置很有迷惑性**：`import torchvision` 失败，报的是 protobuf 版本不匹配 ——
因为 torchvision 会经 `torch.onnx` 导入 `onnx`。装一个与训练无关的包，却让训练代码的第一行
import 就挂了，错误信息还指向另一个库。

恢复：`pip uninstall -y onnx onnxruntime` + 回退 numpy / protobuf 到原版本，
验证 `numpy 1.24.3 / protobuf 5.28.2 / torch 2.3.0 / torchvision 0.18.1 / cuda True`。

> 定制环境里一律锁版本（`包==版本`），或先 `pip install --dry-run` 看它会动什么。
> 详见 [docs/REPORT.md](docs/REPORT.md) 5.4 节。

---

## 数据统计

| 类别 | Train 占比 | Val 占比 | 差值 |
|---|---|---|---|
| background | 35.79% | 36.10% | +0.31 |
| building | 11.06% | 7.21% | −3.85 |
| road | 5.27% | 4.67% | −0.60 |
| water | 6.39% | 11.71% | +5.32 |
| barren | 5.22% | 4.36% | −0.86 |
| forest | 16.07% | 7.37% | **−8.70** |
| agriculture | 20.20% | 28.58% | **+8.38** |

**不平衡度** 6.8 : 1（最少 road 5.27% vs 最多 background 35.79%），属温和区间，纯 CE 可正常收敛。

**train/val 存在显著域偏移**（forest 与 agriculture 合计差 17 个百分点）—— LoveDA 本身为域自适应任务构建，train 与 val 覆盖不同地理环境。这是 val 指标低于 train 的主要原因，而非过拟合。

---

## 引用

```bibtex
@inproceedings{wang2021loveda,
  title={LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation},
  author={Junjue Wang and Zhuo Zheng and Ailong Ma and Xiaoyan Lu and Yanfei Zhong},
  booktitle={NeurIPS Datasets and Benchmarks Track},
  year={2021}
}
```

数据集仅限学术用途，商业使用需遵守 LoveDA 原始许可。

---

## License

代码采用 MIT License。数据集版权归武汉大学 RSIDEA 团队所有。
