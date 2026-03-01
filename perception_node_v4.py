#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AGV 人员跟随感知节点 v4.0
ByteTrack + 深度辅助跟踪
"""

import os
import cv2
import time
import json
import signal
import socket
import logging
import numpy as np
import pyrealsense2 as rs
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

from depth_assisted_tracker import DepthAssistedTracker


# ============================================================
# 配置参数
# ============================================================
CONFIG = {
    # 网络配置
    "NAV_IP": "192.168.2.14",
    "NAV_PORT": 10000,
    "LISTEN_PORT": 9999,

    # 相机配置
    "IMG_WIDTH": 640,
    "IMG_HEIGHT": 480,
    "FPS": 30,

    # 跟踪配置
    "TRACK_THRESH": 0.6,      # 高置信度阈值
    "TRACK_BUFFER": 30,       # 轨迹保持帧数
    "MATCH_THRESH": 0.8,      # IoU 匹配阈值
    "DEPTH_WEIGHT": 0.3,      # 深度特征权重
    "DEPTH_SIM_THRESH": 0.7,  # 深度相似度阈值

    # 距离配置
    "MAX_FOLLOW_DIST": 5.0,   # 最大跟随距离
    "MIN_FOLLOW_DIST": 0.5,   # 最小跟随距离

    # 避障配置
    "OBSTACLE_FRONT_DIST": 0.85,  # 前方障碍物距离阈值
    "OBSTACLE_SIDE_DIST": 0.5,    # 侧方障碍物距离阈值

    # 调试配置
    "SAVE_DEBUG_IMG": True,
    "DEBUG_INTERVAL": 2.0,    # 保存调试图像间隔（秒）
}


# ============================================================
# TensorRT 推理引擎
# ============================================================
class TRTInference:
    """TensorRT YOLO 推理引擎"""

    def __init__(self, engine_path):
        """初始化 TensorRT 引擎"""
        self.logger = trt.Logger(trt.Logger.WARNING)

        # 加载引擎
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings, self.stream = self._allocate_buffers()

        logging.info(f"✓ TensorRT engine loaded: {engine_path}")

    def _allocate_buffers(self):
        """分配 GPU 内存"""
        inputs, outputs, bindings = [], [], []
        stream = cuda.Stream()

        for i in range(self.engine.num_bindings):
            size = trt.volume(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))

            # 分配主机和设备内存
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))

            if self.engine.binding_is_input(i):
                inputs.append({'host': host_mem, 'device': device_mem})
            else:
                outputs.append({'host': host_mem, 'device': device_mem})

        return inputs, outputs, bindings, stream

    def infer(self, img):
        """
        YOLO 推理
        Args:
            img: BGR 图像 (H, W, 3)
        Returns:
            detections: numpy array (N, 5) [x1, y1, x2, y2, score]
        """
        # 预处理
        blob = cv2.resize(img, (640, 640))
        blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB)
        blob = blob.transpose((2, 0, 1)).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob)

        # 拷贝到 GPU
        np.copyto(self.inputs[0]['host'], blob.ravel())
        cuda.memcpy_htod_async(
            self.inputs[0]['device'],
            self.inputs[0]['host'],
            self.stream
        )

        # 推理（兼容 TensorRT 7.1）
        # TensorRT 7.x 使用 execute_async，8.x 使用 execute_async_v2
        try:
            # 尝试 TensorRT 8.x API
            self.context.execute_async_v2(
                bindings=self.bindings,
                stream_handle=self.stream.handle
            )
        except AttributeError:
            # 回退到 TensorRT 7.x API
            self.context.execute_async(
                batch_size=1,
                bindings=self.bindings,
                stream_handle=self.stream.handle
            )

        # 拷贝回 CPU
        cuda.memcpy_dtoh_async(
            self.outputs[0]['host'],
            self.outputs[0]['device'],
            self.stream
        )
        self.stream.synchronize()

        # 后处理
        output = self.outputs[0]['host'].reshape(-1, 85)
        detections = self._postprocess(output, img.shape)

        return detections

    def _postprocess(self, output, img_shape, conf_thresh=0.4, nms_thresh=0.45):
        """
        后处理：NMS + 坐标转换
        """
        h, w = img_shape[:2]
        scale_x, scale_y = w / 640.0, h / 640.0

        boxes, scores = [], []

        for det in output:
            obj_conf = det[4]
            cls_conf = det[5]  # person class
            score = obj_conf * cls_conf

            if score > conf_thresh:
                cx, cy, bw, bh = det[0], det[1], det[2], det[3]

                # 转换到原图坐标
                x1 = int((cx - bw / 2) * scale_x)
                y1 = int((cy - bh / 2) * scale_y)
                x2 = int((cx + bw / 2) * scale_x)
                y2 = int((cy + bh / 2) * scale_y)

                boxes.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(score))

        if not boxes:
            return np.empty((0, 5))

        # NMS
        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, nms_thresh)

        if len(indices) == 0:
            return np.empty((0, 5))

        # 转换为 [x1, y1, x2, y2, score]
        detections = []
        for i in indices.flatten():
            box = boxes[i]
            x1, y1, w, h = box
            x2, y2 = x1 + w, y1 + h
            detections.append([x1, y1, x2, y2, scores[i]])

        return np.array(detections)


# ============================================================
# 主感知节点
# ============================================================
class PerceptionNode:
    """AGV 人员跟随感知节点"""

    def __init__(self, config=None):
        """初始化感知节点"""
        self.cfg = config if config else CONFIG
        self.running = True
        self.active = False  # 跟随模式激活标志

        # 日志配置
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )

        # TensorRT 推理引擎
        engine_path = "models/yolov5s_fp16.engine"
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")
        self.trt_engine = TRTInference(engine_path)

        # 深度辅助跟踪器
        self.tracker = DepthAssistedTracker(
            track_thresh=self.cfg["TRACK_THRESH"],
            track_buffer=self.cfg["TRACK_BUFFER"],
            match_thresh=self.cfg["MATCH_THRESH"],
            frame_rate=self.cfg["FPS"],
            depth_weight=self.cfg["DEPTH_WEIGHT"],
            depth_sim_thresh=self.cfg["DEPTH_SIM_THRESH"]
        )

        # RealSense 相机初始化
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(
            rs.stream.color,
            self.cfg["IMG_WIDTH"],
            self.cfg["IMG_HEIGHT"],
            rs.format.bgr8,
            self.cfg["FPS"]
        )
        config.enable_stream(
            rs.stream.depth,
            self.cfg["IMG_WIDTH"],
            self.cfg["IMG_HEIGHT"],
            rs.format.z16,
            self.cfg["FPS"]
        )

        profile = self.pipeline.start(config)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)

        logging.info(f"✓ RealSense initialized: {self.cfg['IMG_WIDTH']}x{self.cfg['IMG_HEIGHT']}@{self.cfg['FPS']}")

        # UDP 通信
        self.sock_in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_in.bind(('0.0.0.0', self.cfg["LISTEN_PORT"]))
        self.sock_in.setblocking(False)

        self.sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        logging.info(f"✓ UDP initialized: listen={self.cfg['LISTEN_PORT']}, send={self.cfg['NAV_IP']}:{self.cfg['NAV_PORT']}")

        # 调试
        self.debug_dir = "./debug_frames"
        if self.cfg["SAVE_DEBUG_IMG"] and not os.path.exists(self.debug_dir):
            os.makedirs(self.debug_dir)

        # 信号处理
        signal.signal(signal.SIGINT, self._shutdown)

        logging.info("✓ Perception Node v4.0 Ready (ByteTrack + Depth Assisted)")

    def _shutdown(self, signum, frame):
        """优雅关闭"""
        logging.info("Shutting down...")
        self.running = False
        self.pipeline.stop()
        self.sock_in.close()
        self.sock_out.close()
        os._exit(0)

    def _detect_obstacles(self, depth_frame):
        """
        检测障碍物（前方/左侧/右侧）
        Args:
            depth_frame: 深度帧
        Returns:
            (left_blocked, front_blocked, right_blocked)
        """
        depth_data = np.asanyarray(depth_frame.get_data())
        h, w = depth_data.shape

        # 取画面底部 70%-95% 区域（地面障碍物）
        roi_top = int(h * 0.70)
        roi_bottom = int(h * 0.95)
        depth_roi = depth_data[roi_top:roi_bottom, :] * self.depth_scale

        # 分成 10 个扇区
        num_bins = 10
        bin_width = w // num_bins
        bins_dist = []

        for i in range(num_bins):
            sector = depth_roi[:, i * bin_width:(i + 1) * bin_width]
            valid = sector[(sector > 0.1) & (sector < 4.0)]

            if valid.size > 0:
                bins_dist.append(np.percentile(valid, 5))
            else:
                bins_dist.append(4.0)

        # 判断障碍物
        left_blocked = min(bins_dist[0:3]) < self.cfg["OBSTACLE_SIDE_DIST"]
        front_blocked = min(bins_dist[3:7]) < self.cfg["OBSTACLE_FRONT_DIST"]
        right_blocked = min(bins_dist[7:10]) < self.cfg["OBSTACLE_SIDE_DIST"]

        return left_blocked, front_blocked, right_blocked

    def _get_target_depth(self, depth_frame, bbox):
        """
        获取目标的深度值
        Args:
            depth_frame: 深度帧
            bbox: [x1, y1, x2, y2]
        Returns:
            depth: 深度值（米）
        """
        depth_data = np.asanyarray(depth_frame.get_data())
        x1, y1, x2, y2 = map(int, bbox)

        # 取中心 40% 区域
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        rw, rh = int(w * 0.4), int(h * 0.4)

        x1_roi = max(0, cx - rw // 2)
        x2_roi = min(depth_data.shape[1], cx + rw // 2)
        y1_roi = max(0, cy - rh // 2)
        y2_roi = min(depth_data.shape[0], cy + rh // 2)

        roi = depth_data[y1_roi:y2_roi, x1_roi:x2_roi]
        valid = roi[(roi > 150) & (roi < 10000)].astype(np.float32) * self.depth_scale

        if valid.size < 10:
            return 0.0

        # 使用 10th 百分位（更鲁棒）
        depth = float(np.percentile(valid, 10))
        return depth

    def run(self):
        """主循环"""
        logging.info("Starting main loop...")

        frame_count = 0
        last_send_time = 0
        last_debug_time = 0

        while self.running:
            frame_count += 1

            try:
                # 1. 获取相机帧
                frames = self.pipeline.wait_for_frames()
                aligned = self.align.process(frames)

                color_frame = aligned.get_color_frame()
                depth_frame = aligned.get_depth_frame()

                if not color_frame or not depth_frame:
                    continue

                img = np.asanyarray(color_frame.get_data())
                depth_data = np.asanyarray(depth_frame.get_data())

                # 2. 检测障碍物
                left_obs, front_obs, right_obs = self._detect_obstacles(depth_frame)

                # 3. 接收 UDP 命令
                try:
                    data, _ = self.sock_in.recvfrom(1024)
                    cmd = data.decode('utf-8', errors='ignore').lower()

                    if "follow me" in cmd:
                        self.active = True
                        self.tracker.reset()
                        logging.info("[CMD] Follow mode activated")
                    elif "stop follow" in cmd:
                        self.active = False
                        self.tracker.reset()
                        logging.info("[CMD] Follow mode deactivated")
                except BlockingIOError:
                    pass
                except Exception as e:
                    logging.warning(f"UDP receive error: {e}")

                # 4. 跟踪处理
                target_valid = False
                x_offset = 0.0
                target_depth = 0.0
                target_id = -1

                if self.active:
                    # YOLO 检测
                    detections = self.trt_engine.infer(img)

                    # 深度辅助跟踪
                    tracks = self.tracker.update(detections, depth_frame)

                    if len(tracks) > 0:
                        # 选择最接近画面中心的目标
                        img_center_x = self.cfg["IMG_WIDTH"] / 2
                        target = min(tracks, key=lambda t: abs((t.tlbr[0] + t.tlbr[2]) / 2 - img_center_x))

                        # 获取目标信息
                        bbox = target.tlbr
                        cx = (bbox[0] + bbox[2]) / 2
                        target_depth = self._get_target_depth(depth_frame, bbox)

                        # 验证深度有效性
                        if self.cfg["MIN_FOLLOW_DIST"] < target_depth < self.cfg["MAX_FOLLOW_DIST"]:
                            target_valid = True
                            x_offset = (cx - img_center_x) / img_center_x
                            target_id = target.track_id

                            # 绘制目标框
                            x1, y1, x2, y2 = map(int, bbox)
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(img, f"ID:{target_id} D:{target_depth:.2f}m",
                                      (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, (0, 255, 0), 2)

                # 5. 发送 UDP 消息
                now = time.time()
                if now - last_send_time >= (1.0 / 30):  # 30Hz
                    msg = {
                        "active": bool(self.active),
                        "valid": bool(target_valid),
                        "id": int(target_id),
                        "x_offset": float(round(x_offset, 3)),
                        "depth": float(round(target_depth, 3)),
                        "front_blocked": bool(front_obs),
                        "left_blocked": bool(left_obs),
                        "right_blocked": bool(right_obs),
                        "stamp": int(now * 1000)
                    }

                    try:
                        self.sock_out.sendto(
                            json.dumps(msg).encode(),
                            (self.cfg["NAV_IP"], self.cfg["NAV_PORT"])
                        )
                    except Exception as e:
                        logging.warning(f"UDP send error: {e}")

                    last_send_time = now

                # 6. 可视化
                # 绘制避障状态指示灯
                colors = [(0, 255, 0), (0, 0, 255)]  # 绿色/红色
                cv2.circle(img, (40, 440), 10, colors[left_obs], -1)
                cv2.circle(img, (320, 440), 12, colors[front_obs], -1)
                cv2.circle(img, (600, 440), 10, colors[right_obs], -1)

                # 绘制状态文本
                status_text = "ACTIVE" if self.active else "IDLE"
                cv2.putText(img, status_text, (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                          (0, 255, 0) if self.active else (128, 128, 128), 2)

                # 显示
                cv2.imshow("Perception v4.0", img)
                cv2.waitKey(1)

                # 7. 保存调试图像
                if self.cfg["SAVE_DEBUG_IMG"] and (now - last_debug_time > self.cfg["DEBUG_INTERVAL"]):
                    debug_path = f"{self.debug_dir}/frame_{int(now*1000)}.jpg"
                    cv2.imwrite(debug_path, img)
                    last_debug_time = now

            except Exception as e:
                logging.error(f"Main loop error: {e}")
                continue


# ============================================================
# 主程序入口
# ============================================================
if __name__ == "__main__":
    try:
        node = PerceptionNode()
        node.run()
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        raise
