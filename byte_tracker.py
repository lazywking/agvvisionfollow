#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ByteTrack 核心跟踪器实现
基于论文: ByteTrack: Multi-Object Tracking by Associating Every Detection Box
"""

import numpy as np
from collections import OrderedDict
import cv2


class STrack:
    """
    单个跟踪轨迹类
    """
    shared_kalman = None  # 共享卡尔曼滤波器
    track_id_count = 0    # 全局 ID 计数器

    def __init__(self, tlwh, score):
        """
        初始化轨迹
        Args:
            tlwh: [top, left, width, height]
            score: 检测置信度
        """
        # 边界框 (top, left, width, height)
        self._tlwh = np.asarray(tlwh, dtype=np.float32)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.tracklet_len = 0  # 轨迹长度
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0

        # 状态
        self.state = 'new'  # new, tracked, lost, removed

    def predict(self):
        """使用卡尔曼滤波器预测下一帧位置"""
        mean_state = self.mean.copy()
        if self.state != 'tracked':
            mean_state[7] = 0  # 速度置零
        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )

    def activate(self, kalman_filter, frame_id):
        """激活新轨迹"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()

        # 初始化卡尔曼滤波器
        self.mean, self.covariance = self.kalman_filter.initiate(
            self.tlwh_to_xyah(self._tlwh)
        )

        self.tracklet_len = 0
        self.state = 'tracked'
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        """重新激活丢失的轨迹"""
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = 'tracked'
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track, frame_id):
        """更新轨迹"""
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh)
        )
        self.state = 'tracked'
        self.is_activated = True
        self.score = new_track.score

    @property
    def tlwh(self):
        """获取当前边界框 (top, left, width, height)"""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]  # w = aspect_ratio * h
        ret[:2] -= ret[2:] / 2  # 中心点转左上角
        return ret

    @property
    def tlbr(self):
        """获取边界框 (top, left, bottom, right)"""
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]  # (x, y, w, h) -> (x1, y1, x2, y2)
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh):
        """转换为 (center_x, center_y, aspect_ratio, height)"""
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2  # 左上角转中心点
        ret[2] /= ret[3]  # aspect_ratio = w / h
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        """(x1, y1, x2, y2) -> (x, y, w, h)"""
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    def next_id():
        """生成新的轨迹 ID"""
        STrack.track_id_count += 1
        return STrack.track_id_count

    def mark_lost(self):
        """标记为丢失"""
        self.state = 'lost'

    def mark_removed(self):
        """标记为移除"""
        self.state = 'removed'


def iou_batch(bboxes1, bboxes2):
    """
    批量计算 IoU
    Args:
        bboxes1: (N, 4) [x1, y1, x2, y2]
        bboxes2: (M, 4) [x1, y1, x2, y2]
    Returns:
        iou_matrix: (N, M)
    """
    bboxes1 = np.asarray(bboxes1)
    bboxes2 = np.asarray(bboxes2)

    if len(bboxes1) == 0 or len(bboxes2) == 0:
        return np.zeros((len(bboxes1), len(bboxes2)))

    # 计算交集
    xx1 = np.maximum(bboxes1[:, 0][:, None], bboxes2[:, 0])
    yy1 = np.maximum(bboxes1[:, 1][:, None], bboxes2[:, 1])
    xx2 = np.minimum(bboxes1[:, 2][:, None], bboxes2[:, 2])
    yy2 = np.minimum(bboxes1[:, 3][:, None], bboxes2[:, 3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    intersection = w * h

    # 计算并集
    area1 = (bboxes1[:, 2] - bboxes1[:, 0]) * (bboxes1[:, 3] - bboxes1[:, 1])
    area2 = (bboxes2[:, 2] - bboxes2[:, 0]) * (bboxes2[:, 3] - bboxes2[:, 1])
    union = area1[:, None] + area2 - intersection

    iou = intersection / (union + 1e-6)
    return iou


class KalmanFilterXYAH:
    """
    卡尔曼滤波器 (center_x, center_y, aspect_ratio, height)
    """
    def __init__(self):
        ndim, dt = 4, 1.0

        # 状态转移矩阵 F
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # 观测矩阵 H
        self._update_mat = np.eye(ndim, 2 * ndim)

        # 过程噪声
        self._std_weight_position = 1. / 20
        self._std_weight_velocity = 1. / 160

    def initiate(self, measurement):
        """初始化状态"""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3]
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        """预测下一帧"""
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3]
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3]
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = np.dot(self._motion_mat, mean)
        covariance = np.linalg.multi_dot((
            self._motion_mat, covariance, self._motion_mat.T
        )) + motion_cov

        return mean, covariance

    def update(self, mean, covariance, measurement):
        """更新状态"""
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3]
        ]
        innovation_cov = np.diag(np.square(std))

        kalman_gain = np.linalg.multi_dot((
            covariance, self._update_mat.T,
            np.linalg.inv(np.linalg.multi_dot((
                self._update_mat, covariance, self._update_mat.T
            )) + innovation_cov)
        ))
        innovation = measurement - np.dot(self._update_mat, mean)

        new_mean = mean + np.dot(kalman_gain, innovation)
        new_covariance = covariance - np.linalg.multi_dot((
            kalman_gain, self._update_mat, covariance
        ))
        return new_mean, new_covariance


class BYTETracker:
    """
    ByteTrack 多目标跟踪器
    """
    def __init__(self, track_thresh=0.6, track_buffer=30, match_thresh=0.8, frame_rate=30):
        """
        初始化跟踪器
        Args:
            track_thresh: 高置信度检测阈值
            track_buffer: 轨迹保持帧数
            match_thresh: IoU 匹配阈值
            frame_rate: 帧率
        """
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.frame_id = 0
        self.det_thresh = track_thresh + 0.1
        self.buffer_size = int(frame_rate / 30.0 * track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilterXYAH()

        # 轨迹池
        self.tracked_stracks = []  # 正在跟踪的轨迹
        self.lost_stracks = []     # 丢失的轨迹
        self.removed_stracks = []  # 移除的轨迹

    def update(self, detections):
        """
        更新跟踪器
        Args:
            detections: list of [x, y, w, h, score] 或 numpy array (N, 5)
        Returns:
            list of active tracks
        """
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(detections) == 0:
            detections = np.empty((0, 5))
        else:
            detections = np.asarray(detections)

        # 分离高低置信度检测
        scores = detections[:, 4]
        remain_inds = scores > self.track_thresh
        inds_low = scores > 0.1
        inds_high = scores < self.track_thresh

        inds_second = np.logical_and(inds_low, inds_high)
        dets_second = detections[inds_second]
        dets = detections[remain_inds]

        # 转换为 STrack 对象
        if len(dets) > 0:
            detections_high = [STrack(STrack.tlbr_to_tlwh(tlbr[:4]), tlbr[4])
                             for tlbr in dets]
        else:
            detections_high = []

        # 添加已跟踪和丢失的轨迹
        unconfirmed = []
        tracked_stracks = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # 第一轮匹配：已跟踪轨迹 vs 高置信度检测
        strack_pool = self._joint_stracks(tracked_stracks, self.lost_stracks)
        self._predict(strack_pool)

        dists = self._iou_distance(strack_pool, detections_high)
        matches, u_track, u_detection = self._linear_assignment(
            dists, thresh=self.match_thresh
        )

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections_high[idet]
            if track.state == 'tracked':
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # 第二轮匹配：未匹配的轨迹 vs 低置信度检测
        if len(dets_second) > 0:
            detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr[:4]), tlbr[4])
                               for tlbr in dets_second]
        else:
            detections_second = []

        r_tracked_stracks = [strack_pool[i] for i in u_track
                            if strack_pool[i].state == 'tracked']
        dists = self._iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, u_detection_second = self._linear_assignment(
            dists, thresh=0.5
        )

        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == 'tracked':
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # 处理未匹配的轨迹
        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == 'lost':
                track.mark_lost()
                lost_stracks.append(track)

        # 处理未确认的轨迹
        detections_high = [detections_high[i] for i in u_detection]
        dists = self._iou_distance(unconfirmed, detections_high)
        matches, u_unconfirmed, u_detection = self._linear_assignment(
            dists, thresh=0.7
        )

        for itracked, idet in matches:
            unconfirmed[itracked].update(detections_high[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])

        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # 初始化新轨迹
        for inew in u_detection:
            track = detections_high[inew]
            if track.score < self.det_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)

        # 移除长时间丢失的轨迹
        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        # 更新轨迹池
        self.tracked_stracks = [t for t in self.tracked_stracks
                               if t.state == 'tracked']
        self.tracked_stracks = self._joint_stracks(
            self.tracked_stracks, activated_stracks
        )
        self.tracked_stracks = self._joint_stracks(
            self.tracked_stracks, refind_stracks
        )
        self.lost_stracks = self._sub_stracks(self.lost_stracks,
                                             self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = self._sub_stracks(self.lost_stracks,
                                             self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = self._remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks
        )

        return [track for track in self.tracked_stracks if track.is_activated]

    def _predict(self, stracks):
        """预测所有轨迹的下一帧位置"""
        for strack in stracks:
            strack.predict()

    def _iou_distance(self, atracks, btracks):
        """计算两组轨迹之间的 IoU 距离矩阵"""
        if len(atracks) > 0 and isinstance(atracks[0], np.ndarray):
            atlbrs = atracks
        else:
            atlbrs = [track.tlbr for track in atracks]

        if len(btracks) > 0 and isinstance(btracks[0], np.ndarray):
            btlbrs = btracks
        else:
            btlbrs = [track.tlbr for track in btracks]

        ious = iou_batch(atlbrs, btlbrs)
        cost_matrix = 1 - ious
        return cost_matrix

    def _linear_assignment(self, cost_matrix, thresh):
        """
        线性分配（匈牙利算法）
        Returns:
            matches: 匹配对 [(track_idx, det_idx), ...]
            unmatched_a: 未匹配的轨迹索引
            unmatched_b: 未匹配的检测索引
        """
        if cost_matrix.size == 0:
            return np.empty((0, 2), dtype=int), \
                   tuple(range(cost_matrix.shape[0])), \
                   tuple(range(cost_matrix.shape[1]))

        matches, unmatched_a, unmatched_b = [], [], []
        cost, x, y = self._lap(cost_matrix, thresh)

        for ix, mx in enumerate(x):
            if mx >= 0:
                matches.append([ix, mx])
        unmatched_a = np.where(x < 0)[0]
        unmatched_b = np.where(y < 0)[0]

        return np.asarray(matches), unmatched_a, unmatched_b

    def _lap(self, cost_matrix, thresh):
        """简化的线性分配问题求解"""
        if cost_matrix.shape[0] == 0 or cost_matrix.shape[1] == 0:
            return 0, np.full(cost_matrix.shape[0], -1), \
                   np.full(cost_matrix.shape[1], -1)

        # 贪心匹配
        cost_matrix = cost_matrix.copy()
        x = np.full(cost_matrix.shape[0], -1, dtype=int)
        y = np.full(cost_matrix.shape[1], -1, dtype=int)

        for i in range(cost_matrix.shape[0]):
            j = np.argmin(cost_matrix[i])
            if cost_matrix[i, j] < thresh:
                if y[j] == -1:  # 该检测未被匹配
                    x[i] = j
                    y[j] = i
                else:  # 该检测已被匹配，比较代价
                    prev_i = y[j]
                    if cost_matrix[i, j] < cost_matrix[prev_i, j]:
                        x[prev_i] = -1
                        x[i] = j
                        y[j] = i

        return 0, x, y

    @staticmethod
    def _joint_stracks(tlista, tlistb):
        """合并两个轨迹列表"""
        exists = {}
        res = []
        for t in tlista:
            exists[t.track_id] = 1
            res.append(t)
        for t in tlistb:
            tid = t.track_id
            if not exists.get(tid, 0):
                exists[tid] = 1
                res.append(t)
        return res

    @staticmethod
    def _sub_stracks(tlista, tlistb):
        """从 tlista 中减去 tlistb"""
        stracks = {}
        for t in tlista:
            stracks[t.track_id] = t
        for t in tlistb:
            tid = t.track_id
            if stracks.get(tid, 0):
                del stracks[tid]
        return list(stracks.values())

    @staticmethod
    def _remove_duplicate_stracks(stracksa, stracksb):
        """移除重复轨迹，保留 stracksa 中的"""
        pdist = iou_batch([t.tlbr for t in stracksa],
                         [t.tlbr for t in stracksb])
        pairs = np.where(pdist < 0.15)
        dupa, dupb = [], []
        for p, q in zip(*pairs):
            timep = stracksa[p].frame_id - stracksa[p].start_frame
            timeq = stracksb[q].frame_id - stracksb[q].start_frame
            if timep > timeq:
                dupb.append(q)
            else:
                dupa.append(p)
        resa = [t for i, t in enumerate(stracksa) if i not in dupa]
        resb = [t for i, t in enumerate(stracksb) if i not in dupb]
        return resa, resb
