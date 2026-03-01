#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度辅助跟踪器
结合 ByteTrack 和深度特征，提升多人场景下的识别能力
"""

import numpy as np
from byte_tracker import BYTETracker, STrack
from depth_feature_extractor import DepthFeatureExtractor


class DepthAssistedTracker:
    """
    深度辅助跟踪器
    在 ByteTrack 基础上增加深度特征验证
    """
    def __init__(self,
                 track_thresh=0.6,
                 track_buffer=30,
                 match_thresh=0.8,
                 frame_rate=30,
                 depth_scale=0.001,
                 depth_weight=0.3,
                 depth_sim_thresh=0.7):
        """
        初始化
        Args:
            track_thresh: 高置信度检测阈值
            track_buffer: 轨迹保持帧数
            match_thresh: IoU 匹配阈值
            frame_rate: 帧率
            depth_scale: 深度缩放因子
            depth_weight: 深度特征权重 [0, 1]
            depth_sim_thresh: 深度相似度阈值
        """
        # ByteTrack 核心
        self.byte_tracker = BYTETracker(
            track_thresh=track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            frame_rate=frame_rate
        )

        # 深度特征提取器
        self.depth_extractor = DepthFeatureExtractor(depth_scale=depth_scale)

        # 深度特征库 {track_id: depth_feature}
        self.depth_features = {}

        # 参数
        self.depth_weight = depth_weight
        self.depth_sim_thresh = depth_sim_thresh
        self.ema_alpha = 0.1  # EMA 更新系数

    def update(self, detections, depth_frame):
        """
        更新跟踪器
        Args:
            detections: list of [x1, y1, x2, y2, score] 或 numpy array (N, 5)
            depth_frame: 深度图 (H, W) uint16 或 numpy array
        Returns:
            list of active tracks with depth validation
        """
        # 1. ByteTrack 基础跟踪
        tracks = self.byte_tracker.update(detections)

        # 2. 深度特征提取和验证
        validated_tracks = []

        for track in tracks:
            bbox = track.tlbr  # [x1, y1, x2, y2]

            # 提取当前帧的深度特征
            current_feat = self.depth_extractor.extract(depth_frame, bbox)

            # 检查是否为零向量（提取失败）
            if np.linalg.norm(current_feat) < 1e-6:
                # 深度特征提取失败，但仍保留轨迹
                validated_tracks.append(track)
                continue

            track_id = track.track_id

            # 如果是新轨迹，保存特征
            if track_id not in self.depth_features:
                self.depth_features[track_id] = current_feat
                validated_tracks.append(track)
            else:
                # 验证身份（防止 ID Switch）
                stored_feat = self.depth_features[track_id]
                similarity = self.depth_extractor.compute_similarity(
                    stored_feat, current_feat
                )

                if similarity >= self.depth_sim_thresh:
                    # 身份验证通过，EMA 更新特征
                    self.depth_features[track_id] = \
                        stored_feat * (1 - self.ema_alpha) + \
                        current_feat * self.ema_alpha
                    validated_tracks.append(track)
                else:
                    # 身份验证失败，标记为可疑
                    # 可以选择：1) 丢弃该轨迹 2) 保留但降低置信度
                    # 这里选择保留但标记
                    track.suspicious = True
                    validated_tracks.append(track)

        # 3. 清理已移除轨迹的特征
        active_ids = {t.track_id for t in validated_tracks}
        removed_ids = [tid for tid in self.depth_features.keys()
                      if tid not in active_ids]
        for tid in removed_ids:
            del self.depth_features[tid]

        return validated_tracks

    def get_depth_feature(self, track_id):
        """获取指定轨迹的深度特征"""
        return self.depth_features.get(track_id, None)

    def reset(self):
        """重置跟踪器"""
        self.byte_tracker = BYTETracker(
            track_thresh=self.byte_tracker.track_thresh,
            track_buffer=self.byte_tracker.buffer_size,
            match_thresh=self.byte_tracker.match_thresh,
            frame_rate=30
        )
        self.depth_features.clear()
