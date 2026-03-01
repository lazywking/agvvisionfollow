#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本：ByteTrack + 深度辅助跟踪
"""

import numpy as np
import cv2
from byte_tracker import BYTETracker
from depth_feature_extractor import DepthFeatureExtractor
from depth_assisted_tracker import DepthAssistedTracker


def test_byte_tracker():
    """测试 ByteTrack 基础功能"""
    print("=" * 50)
    print("测试 1: ByteTrack 基础跟踪")
    print("=" * 50)

    tracker = BYTETracker(track_thresh=0.6, track_buffer=30)

    # 模拟检测结果 [x1, y1, x2, y2, score]
    detections_frame1 = np.array([
        [100, 100, 200, 300, 0.9],
        [400, 150, 500, 350, 0.85]
    ])

    detections_frame2 = np.array([
        [105, 105, 205, 305, 0.88],
        [405, 155, 505, 355, 0.83]
    ])

    # 第一帧
    tracks = tracker.update(detections_frame1)
    print(f"Frame 1: {len(tracks)} tracks")
    for t in tracks:
        print(f"  Track ID={t.track_id}, bbox={t.tlbr}")

    # 第二帧
    tracks = tracker.update(detections_frame2)
    print(f"Frame 2: {len(tracks)} tracks")
    for t in tracks:
        print(f"  Track ID={t.track_id}, bbox={t.tlbr}")

    print("✓ ByteTrack 测试通过\n")


def test_depth_feature_extractor():
    """测试深度特征提取"""
    print("=" * 50)
    print("测试 2: 深度特征提取")
    print("=" * 50)

    extractor = DepthFeatureExtractor(depth_scale=0.001)

    # 创建模拟深度图
    depth_frame = np.random.randint(500, 2000, (480, 640), dtype=np.uint16)

    # 提取特征
    bbox = [200, 150, 400, 450]  # [x1, y1, x2, y2]
    feature = extractor.extract(depth_frame, bbox)

    print(f"特征维度: {feature.shape}")
    print(f"特征范数: {np.linalg.norm(feature):.4f}")
    print(f"特征范围: [{feature.min():.4f}, {feature.max():.4f}]")

    # 测试相似度计算
    feature2 = extractor.extract(depth_frame, [205, 155, 405, 455])
    similarity = extractor.compute_similarity(feature, feature2)
    print(f"相似度: {similarity:.4f}")

    print("✓ 深度特征提取测试通过\n")


def test_depth_assisted_tracker():
    """测试深度辅助跟踪"""
    print("=" * 50)
    print("测试 3: 深度辅助跟踪")
    print("=" * 50)

    tracker = DepthAssistedTracker(
        track_thresh=0.6,
        depth_sim_thresh=0.7
    )

    # 模拟深度图
    depth_frame = np.random.randint(500, 2000, (480, 640), dtype=np.uint16)

    # 模拟检测
    detections = np.array([
        [100, 100, 200, 300, 0.9],
        [400, 150, 500, 350, 0.85]
    ])

    # 更新跟踪器
    tracks = tracker.update(detections, depth_frame)

    print(f"跟踪目标数: {len(tracks)}")
    for t in tracks:
        print(f"  Track ID={t.track_id}, bbox={t.tlbr}")
        depth_feat = tracker.get_depth_feature(t.track_id)
        if depth_feat is not None:
            print(f"    深度特征维度: {depth_feat.shape}")

    print("✓ 深度辅助跟踪测试通过\n")


def test_video_tracking():
    """测试视频跟踪（需要摄像头）"""
    print("=" * 50)
    print("测试 4: 视频跟踪（可选）")
    print("=" * 50)

    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("⚠ 未检测到摄像头，跳过视频测试")
            return

        print("按 'q' 退出视频测试")

        tracker = BYTETracker(track_thresh=0.6)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 这里需要 YOLO 检测，暂时跳过
            # detections = yolo_detect(frame)
            # tracks = tracker.update(detections)

            cv2.imshow("Video Test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("✓ 视频跟踪测试完成\n")

    except Exception as e:
        print(f"⚠ 视频测试失败: {e}\n")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("ByteTrack + 深度辅助跟踪 - 测试套件")
    print("=" * 50 + "\n")

    try:
        test_byte_tracker()
        test_depth_feature_extractor()
        test_depth_assisted_tracker()
        # test_video_tracking()  # 可选

        print("=" * 50)
        print("✓ 所有测试通过！")
        print("=" * 50)

    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        raise
