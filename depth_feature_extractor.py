#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度特征提取器
用于从 RealSense 深度图中提取目标的深度签名，用于身份识别
"""

import numpy as np
import cv2


class DepthFeatureExtractor:
    """
    深度特征提取器
    提取 128 维深度签名向量
    """
    def __init__(self, depth_scale=0.001, feature_dim=128):
        """
        初始化
        Args:
            depth_scale: 深度缩放因子（RealSense 默认 0.001）
            feature_dim: 特征维度（默认 128）
        """
        self.depth_scale = depth_scale
        self.feature_dim = feature_dim

        # 深度范围（米）
        self.min_depth = 0.3
        self.max_depth = 5.0

        # 直方图参数
        self.hist_bins = 32
        self.grad_bins = 32
        self.grid_size = 8  # 8x8 网格

    def extract(self, depth_frame, bbox):
        """
        提取深度特征
        Args:
            depth_frame: 深度图 (H, W) uint16 或 numpy array
            bbox: 边界框 [x1, y1, x2, y2] 或 [x, y, w, h]
        Returns:
            feature: 128 维特征向量，归一化到单位长度
        """
        # 转换边界框格式
        if len(bbox) == 4:
            if bbox[2] > bbox[0]:  # [x1, y1, x2, y2]
                x1, y1, x2, y2 = map(int, bbox)
            else:  # [x, y, w, h]
                x1, y1 = int(bbox[0]), int(bbox[1])
                x2, y2 = int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3])
        else:
            raise ValueError("bbox must be [x1, y1, x2, y2] or [x, y, w, h]")

        # 提取 ROI
        if isinstance(depth_frame, np.ndarray):
            depth_roi = depth_frame[y1:y2, x1:x2].copy()
        else:
            depth_roi = np.asanyarray(depth_frame.get_data())[y1:y2, x1:x2]

        # 转换为米
        depth_roi = depth_roi.astype(np.float32) * self.depth_scale

        # 过滤无效深度
        valid_mask = (depth_roi > self.min_depth) & (depth_roi < self.max_depth)

        if valid_mask.sum() < 50:
            # 有效像素太少，返回零向量
            return np.zeros(self.feature_dim, dtype=np.float32)

        # 提取三种特征
        hist_feat = self._extract_depth_histogram(depth_roi, valid_mask)
        grad_feat = self._extract_gradient_histogram(depth_roi, valid_mask)
        grid_feat = self._extract_spatial_grid(depth_roi, valid_mask)

        # 拼接特征
        feature = np.concatenate([hist_feat, grad_feat, grid_feat])

        # L2 归一化
        norm = np.linalg.norm(feature)
        if norm > 1e-6:
            feature = feature / norm

        return feature

    def _extract_depth_histogram(self, depth_roi, valid_mask):
        """
        提取深度直方图特征（32维）
        """
        valid_depths = depth_roi[valid_mask]

        if len(valid_depths) == 0:
            return np.zeros(self.hist_bins, dtype=np.float32)

        hist, _ = np.histogram(
            valid_depths,
            bins=self.hist_bins,
            range=(self.min_depth, self.max_depth)
        )

        # 归一化
        hist = hist.astype(np.float32)
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist = hist / hist_sum

        return hist

    def _extract_gradient_histogram(self, depth_roi, valid_mask):
        """
        提取深度梯度直方图特征（32维）
        反映深度变化的剧烈程度
        """
        # 计算梯度
        grad_x = cv2.Sobel(depth_roi, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth_roi, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)

        # 只保留有效区域的梯度
        valid_grads = grad_mag[valid_mask]

        if len(valid_grads) == 0:
            return np.zeros(self.grad_bins, dtype=np.float32)

        # 梯度直方图
        hist, _ = np.histogram(
            valid_grads,
            bins=self.grad_bins,
            range=(0, 0.5)  # 梯度范围
        )

        # 归一化
        hist = hist.astype(np.float32)
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist = hist / hist_sum

        return hist

    def _extract_spatial_grid(self, depth_roi, valid_mask):
        """
        提取空间网格特征（64维：8x8）
        反映深度的空间分布
        """
        h, w = depth_roi.shape

        if h < self.grid_size or w < self.grid_size:
            # ROI 太小，直接 resize
            grid = cv2.resize(
                depth_roi,
                (self.grid_size, self.grid_size),
                interpolation=cv2.INTER_NEAREST
            )
        else:
            # 分块平均
            grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
            cell_h = h // self.grid_size
            cell_w = w // self.grid_size

            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    y1 = i * cell_h
                    y2 = (i + 1) * cell_h if i < self.grid_size - 1 else h
                    x1 = j * cell_w
                    x2 = (j + 1) * cell_w if j < self.grid_size - 1 else w

                    cell = depth_roi[y1:y2, x1:x2]
                    cell_mask = valid_mask[y1:y2, x1:x2]

                    if cell_mask.sum() > 0:
                        grid[i, j] = cell[cell_mask].mean()
                    else:
                        grid[i, j] = 0.0

        # 展平并标准化
        grid_flat = grid.flatten()
        mean = grid_flat.mean()
        std = grid_flat.std()

        if std > 1e-6:
            grid_flat = (grid_flat - mean) / std
        else:
            grid_flat = np.zeros_like(grid_flat)

        return grid_flat

    def compute_similarity(self, feat1, feat2):
        """
        计算两个特征向量的相似度（余弦相似度）
        Args:
            feat1, feat2: 特征向量
        Returns:
            similarity: [0, 1]，1 表示完全相同
        """
        if feat1 is None or feat2 is None:
            return 0.0

        # 余弦相似度
        similarity = np.dot(feat1, feat2)

        # 限制在 [0, 1]
        similarity = np.clip(similarity, 0.0, 1.0)

        return float(similarity)
