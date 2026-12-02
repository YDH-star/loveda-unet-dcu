"""分割评测指标：基于混淆矩阵累积，避免逐 batch 平均带来的偏差。"""
import numpy as np
import torch


class SegMetric:
    def __init__(self, num_classes=7, ignore_index=255):
        self.n = num_classes
        self.ignore = ignore_index
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, target):
        """pred: (B,H,W) int, target: (B,H,W) int"""
        p = pred.detach().flatten().cpu().numpy()
        t = target.detach().flatten().cpu().numpy()
        keep = (t != self.ignore) & (t >= 0) & (t < self.n)
        p, t = p[keep], t[keep]
        idx = t * self.n + p
        binc = np.bincount(idx, minlength=self.n ** 2)
        self.mat += binc.reshape(self.n, self.n)

    def compute(self):
        mat = self.mat
        tp = np.diag(mat)
        fp = mat.sum(0) - tp
        fn = mat.sum(1) - tp
        denom = tp + fp + fn
        iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
        acc = np.where(mat.sum(1) > 0, tp / np.maximum(mat.sum(1), 1), np.nan)
        return {
            "miou": float(np.nanmean(iou)),
            # 注意：macc 是「各类召回率的宏平均」，不是像素准确率。
            # acc_i = tp_i / 该 GT 类的总像素，即 recall_i；而 recall 恒 >= IoU，
            # 所以 macc 必然 >= miou，不能拿两者的大小关系论证任何事。
            "macc": float(np.nanmean(acc)),
            "iou": iou,
            "acc": acc,
        }

    def reset(self):
        self.mat[:] = 0


class ConfusionLogger:
    """把混淆矩阵存成 npy，方便事后画归一化混淆矩阵图。"""

    @staticmethod
    def save(metric, path):
        np.save(path, metric.mat)
