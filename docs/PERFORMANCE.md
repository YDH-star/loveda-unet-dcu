# 性能基准与优化记录

> 本文件记录海光 DCU 上 U-Net 训练/推理的性能数据与优化过程。
> 原则：**先 profiler 定位，再动手优化；每一档改动都要有可复现的测量方式。**

---

## 一、硬件与软件环境

| 项 | 值 |
|---|---|
| 加速卡 | 海光 DCU Z100L 16 GB |
| 架构代号 | `gfx906:sramecc-:xnack-`（Vega20 系） |
| 计算能力 | `cc (9,0)` |
| 功耗上限 | 300 W |
| CPU | 8 核 |
| 内存上限 | 27.88 GB（cgroup `memory.max = 29938941952`） |
| 存储 | parastor 并行文件系统（网络存储，小文件随机读延迟高） |
| DTK | 24.04.2（HIP 5.7.24311） |
| PyTorch | 2.3.0+das.opt1.dtk24042 |
| 模型 | U-Net + ResNet34，24.43 M 参数 |
| 输入 | 512 × 512 |

> 注：`free -g` 显示的 123 GB 是宿主机内存，容器实际受 cgroup 限制在 27.88 GB，超限会被静默 OOM kill。

---

## 二、基准测试

### 2.1 纯算力上限（不含数据加载）

数据在显存中直接生成，只测 forward + backward + optimizer step。

| batch | 吞吐 (img/s) | 显存峰值 (GB) | 备注 |
|---|---|---|---|
| 2 | 35.7 | 1.03 | BN 统计不稳 |
| **6** | **44.1** | **2.46** | **吞吐拐点** |
| 12 | 44.4 | 4.63 | 无额外收益，算力饱和 |

**结论**：batch 2→6 提升 24%，6→12 仅 0.7%。DCU 在 batch 6 时算力已饱和，增加 batch 只增加显存占用。

### 2.2 数据管线上限（只跑 DataLoader）

| num_workers | 吞吐 (img/s) | 相对 0 |
|---|---|---|
| 0 | 7.6 | 1.0x |
| 4 | 23.4 | 3.1x |
| 8 | 37.6 | 4.9x（仍未饱和） |

**结论**：单调上升，数据管线是明确瓶颈。

**根因分析**：单 worker 下每样本耗时 **131 ms**，而 1024×1024 PNG 解码仅需 20~30 ms，**约 100 ms 是 IO 等待**。
parastor 为网络文件系统，小文件随机读延迟高，每 epoch 需读取 2523 组文件（图 ~1.5MB + 标签 ~0.1MB）。
增加 worker 的本质不是加速计算，而是**用并发掩盖 IO 延迟**。

### 2.3 端到端训练（batch 6 / 4 workers / fp32）

| 指标 | 值 |
|---|---|
| 训练吞吐 | 30.4 img/s（34 轮均值，区间 26.0~31.4） |
| 验证延迟 | 34.3 ms/img（均值） |
| 显存峰值 | 2.50 GB / 16 GB（16%） |
| 单 epoch 耗时 | 约 2.2 min |

**瓶颈判定**：数据上限 37.6 略低于算力上限 44.1（差 15%），实际端到端 30.4 —— 数据略卡，但单纯优化数据最多只能拿到 44 img/s，之后撞算力天花板。

### 2.4 运行时监控

```
hy-smi
DCU  Temp    AvgPwr  PwrCap   VRAM%  DCU%
0    63.0C   171.0W  300.0W   21%    100%
```

| 观察 | 解读 |
|---|---|
| DCU 利用率 100% | 卡在全力工作，无空转 |
| 功耗 171 W / 300 W（57%） | **算力单元未喂满**，fp32 卷积在 gfx906 上算力密度低 |
| VRAM 21%（约 3.4 GB） | 与训练日志 peak 2.50 GB 一致 |

功耗与利用率的不匹配，说明存在大量小算子与访存开销 —— 这是 AMP 的主要收益来源。

---

## 三、优化路线

| 阶段 | 手段 | 目标吞吐 | 依据 | 状态 |
|---|---|---|---|---|
| Baseline | batch 6 / 4 workers / fp32 | 30.4 | 实测 | 完成 |
| L1 | workers 4 → 8 | ~37 | 2.2 节数据 | 待做 |
| L2 | 预切片存 512 | ~44 | 触及算力天花板 | 待做 |
| L3 | AMP fp16 | 算力 → 80+ | gfx906 fp16 为 fp32 的 2 倍 | 待做 |
| L4 | 预打包 npy + memmap | 数据跟上算力 | 消除随机小文件 IO | 待做 |

**容量估算**：512×512 全量切片约 7.4 GB（2523 × 4 × 0.75 MB），容器内存 27.88 GB —— 理论上可全量驻留。但多进程会各自复制，实际需共享内存或 memmap 才能共享。

---

## 四、优化记录表

> 每完成一档优化，填一行。**验收标准：同一配置文件、同一数据、连续 3 次测量取中位数。**

| # | 优化项 | 配置 | 吞吐 (img/s) | 显存 (GB) | 相对基线 | mIoU | 验证方式 |
|---|---|---|---|---|---|---|---|
| P00 | Baseline | bs6 / nw4 / fp32 | 30.4 | 2.50 | 1.00x | 0.5128 | 端到端训练 |
| P01 | workers 4→8 | | | | | | |
| P02 | 预切片 512 | | | | | | |
| P03 | AMP fp16 | | | | | | |
| P04 | channels_last | | | | | | |
| P05 | 固定 shape + ONNX 推理 | | | | | | |
| P06 | 自定义 HIP 算子 | | | | | | |

**AMP 验收标准**：mIoU 掉幅 < 0.5 才采纳；若掉幅过大，回退 bf16 或对特定算子保持 fp32。

---

## 五、测量脚本（可复现）

### 5.1 纯算力

```python
import time, torch, yaml, sys
sys.path.insert(0, '.')
from src.models.unet import build_model

cfg = yaml.safe_load(open('configs/baseline.yaml'))
model = build_model(7, cfg['model']['pretrained']).cuda()
crit = torch.nn.CrossEntropyLoss().cuda()

for bs in [2, 6, 12]:
    x = torch.randn(bs, 3, 512, 512, device='cuda')
    y = torch.randint(0, 7, (bs, 512, 512), device='cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(3):
        opt.zero_grad(); crit(model(x), y).backward(); opt.step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        opt.zero_grad(); crit(model(x), y).backward(); opt.step()
    torch.cuda.synchronize()
    print(f"batch {bs}: {bs*10/(time.time()-t):.1f} img/s "
          f"| peak {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
```

### 5.2 数据管线

```python
import time, sys
sys.path.insert(0, '.')
from src.loveda import build_loader

for nw in [0, 4, 8]:
    dl = build_loader('data/index.csv', 'train', 512, 6, nw, True)
    it = iter(dl); next(it)
    t = time.time(); n = 0
    for i, (x, y) in enumerate(dl):
        n += x.size(0)
        if i >= 30: break
    print(f"num_workers={nw}: {n/(time.time()-t):.1f} img/s")
```

### 5.3 profiling（待补充）

```bash
# 单步 profile，看 kernel / memcpy / 空闲占比
rocprof --stats python train.py --config configs/baseline.yaml --override epochs=1
```

---

## 六、观察与结论

1. **batch 6 是最优配置** —— 算力在此饱和，与设计时的估算一致。
2. **显存不是约束** —— 2.5 GB / 16 GB，还有大量空间可做多尺度训练或并行实验。
3. **数据管线是首要瓶颈** —— 网络存储的小文件随机读是根因，预切片 + 打包是正解。
4. **功耗利用率仅 57%** —— fp32 下算力密度不足，AMP 是下一个最大杠杆。
5. **单纯优化数据有天花板** —— 数据上限 37.6 vs 算力上限 44.1，必须配合精度优化才能突破。

---

_最后更新：2026-11-30_
