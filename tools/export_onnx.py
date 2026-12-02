"""ONNX 导出 + 数值一致性验证（P08）。

导出固定 shape（1×3×512×512）的推理图，然后在 CPU 上用 onnxruntime 与 PyTorch
跑同一份输入，比对：
  - 最大绝对误差 / 平均绝对误差
  - 余弦相似度
  - **argmax 一致率**（对分割任务最直观：多少像素的类别判断相同）

为什么要单独做这一步：本项目的目标平台（gfx906 / DTK）没有可用的 onnxruntime ROCm
执行后端，所以"加速"无法测；但**导出是否正确、数值是否等价**是可以验证的。
分清"做不到"和"没做" —— 前者是平台限制，后者是工作缺失。

    pip install onnx onnxruntime
    python tools/export_onnx.py
    python tools/export_onnx.py --ckpt ckpt/e01w/best.pth --out ckpt/e01w/model.onnx

注意：导出在 CPU 上完成（不依赖 DCU 算子），模型以 fp32 导出。

⚠️ 在本项目的主环境中**不要安装** onnx：它会被 torchvision 经 torch.onnx 间接导入，
而 onnx 新版要求 numpy>=2 / protobuf>=6，与 torch 2.3.0+das 的 ABI 冲突，
装上之后 `import torchvision` 直接失败（详见 docs/REPORT.md 5.4）。
本脚本保留是为了在独立环境（有适配的 onnx 版本或 TensorRT/ROCm EP 的机器）上复用。
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.unet import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/e01_weighted.yaml")
    ap.add_argument("--ckpt", default="ckpt/e01w/best.pth")
    ap.add_argument("--out", default=None, help="默认与 ckpt 同目录的 model.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    try:
        import onnx  # noqa: F401
    except ImportError:
        sys.exit("缺少 onnx：pip install onnx onnxruntime")

    cfg = yaml.safe_load(open(args.config))
    n_cls = cfg["model"]["num_classes"]
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "model.onnx")

    # 模型放在 CPU 上导出，避免依赖任何 DCU 专有算子
    model = build_model(n_cls, None, cfg["model"].get("use_attention", False))
    ck = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ck["model"])
    model.eval()
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"权重 {args.ckpt} | epoch {ck['epoch']} | {n_par:.2f} M 参数")

    dummy = torch.randn(1, 3, args.size, args.size)
    t0 = time.time()
    # dynamo 参数是 torch>=2.5 才有的，容器里是 2.3，按版本决定是否传
    ver = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    extra = {"dynamo": False} if ver >= (2, 5) else {}
    torch.onnx.export(
        model, dummy, out,
        input_names=["image"], output_names=["logits"],
        opset_version=args.opset,
        do_constant_folding=True,
        **extra,
    )
    dt = time.time() - t0
    mb = os.path.getsize(out) / 1024 ** 2
    print(f"导出完成：{out}  {mb:.1f} MB  耗时 {dt:.1f}s  (opset {args.opset})")

    try:
        import onnx
        m = onnx.load(out)
        onnx.checker.check_model(m)
        print(f"onnx.checker 通过 | 图输入 {[i.name for i in m.graph.input]} "
              f"输出 {[o.name for o in m.graph.output]}")
    except Exception as e:                     # checker 失败不应吞掉，显式报出来
        print(f"[warn] onnx.checker 未通过: {e}")

    if args.skip_verify:
        return
    try:
        import onnxruntime as ort
    except ImportError:
        print("未安装 onnxruntime，跳过数值验证")
        return

    print(f"onnxruntime {ort.__version__} | 可用后端 {ort.get_available_providers()}")
    has_gpu = any(p in ("ROCMExecutionProvider", "CUDAExecutionProvider")
                  for p in ort.get_available_providers())
    if not has_gpu:
        print("[note] 只有 CPU 后端 —— 本平台无 ROCm EP，因此只做正确性验证，不测加速")

    torch.manual_seed(0)
    x = torch.randn(1, 3, args.size, args.size)
    with torch.no_grad():
        y_pt = model(x).numpy()

    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {"image": x.numpy()})[0]

    diff = np.abs(y_pt - y_ort)
    cos = float((y_pt.ravel() @ y_ort.ravel()) /
                (np.linalg.norm(y_pt) * np.linalg.norm(y_ort) + 1e-12))
    agree = float((y_pt.argmax(1) == y_ort.argmax(1)).mean())
    print(f"数值对比：max|Δ|={diff.max():.2e}  mean|Δ|={diff.mean():.2e}  "
          f"cos={cos:.6f}  argmax 一致率={agree * 100:.4f}%")
    # 逐像素类别一致率 100% 才算真正等价
    print("结论：" + ("导出等价（argmax 完全一致）" if agree == 1.0
                    else "存在像素级差异，需检查该图的数值精度"))


if __name__ == "__main__":
    main()
