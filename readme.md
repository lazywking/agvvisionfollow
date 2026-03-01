AGV 跟随系统（Jetson 感知 → ROS 控制 → 底盘） ############################################ #Phase1 AGV 跟随系统完整时序图（口令 → 模式 → 感知 → 控制 → 底盘） ┌──────────────────┐ ┌────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐ │ 用户（遥控器） │ │ ROS PC (follow) │ │ Jetson 感知端 (TRT) │ │ ROS 控制器 (PID) │ │ AGV 底盘控制器 │ └─────────┬────────┘ └──────────┬──────────┘ └──────────┬────────────┘ └──────────┬────────────┘ └──────────┬────────────┘ │ │ │ │ │ │ 1) 用户按键 → /udp_hw_cmd │ │ │ │ ├──────────────────────────────►│ │ │ │ │ │ │ │ │ │ │ 2) 模式切换 (FOLLOW_ME) │ │ │ │ ├──────────────────────────────►│ │ │ │ │ 发送 UDP: "follow me" │ │ │ │ │ │ │ │ │ │ │ 3) Jetson 激活跟随模式 │ │ │ │ │ 开始 YOLO + 深度推理 │ │ │ │ │ │ │ │ │ │ 4) 每帧输出目标 JSON │ │ │ │ ├──────────────────────────────►│ │ │ │ │ {active, valid, id, x_offset, depth, stamp} │ │ │ │ │ │ │ │ │ │ 5) 控制器接收感知数据 │ │ │ │ │ 目标有效？ │ │ │ │ │ │ │ │ │ │ 6) FOLLOW_ME 模式下执行 PID │ │ │ │ │ 计算 v, w │ │ │ │ │ │ │ │ │ │ 7) 发布 /cmd_vel │ │ │ │ ├──────────────────────────────►│ │ │ │ │ │ │ │ │ │ │ 8) 底盘执行运动 │ │ │ │ │ │ │ │ │ │ │ │ │ │ │ │ │ 9) 用户按键 → STOP FOLLOW │ │ │ ├──────────────────────────────►│ │ │ │ │ │ │ │ │ │ │ 10) 发送 UDP: "stop follow" │ │ │ │ ├──────────────────────────────►│ │ │ │ │ │ 11) Jetson 停止跟随模式 │ │ │ │ │ active=False │ │ │ │ │ │ │ │ │ │ │ 12) 控制器停止车辆 │ │ │ │ ├──────────────────────────────►│ │ │ │ │ │ 时序图说明（逐步解释） ① 用户输入口令（遥控器 → /udp_hw_cmd） 用户按键（如 9 = FOLLOW_ME） ROS PC 收到 /udp_hw_cmd ② ROS PC 切换模式 FOLLOW_ME → 发送 "follow me" 给 Jetson IDLE/MANUAL → 发送 "stop follow" ③ Jetson 感知端进入对应模式 收到 "follow me" → active=True 收到 "stop follow" → active=False ④ Jetson 执行 YOLO + 深度推理 每帧输出： { "active": true, "valid": true, "id": 1, "x_offset": -0.32, "depth": 1.85, "stamp": 1772006865048 } 通过 UDP 发给 ROS PC。 ⑤ ROS PC 接收感知数据 发布 /person_tracks 若 FOLLOW_ME 模式 → 进入 PID 控制 ⑥ PID 控制器计算速度 基于 depth → 线速度 v 基于 x_offset → 角速度 w 限幅 + 滤波 ⑦ 发布 /cmd_vel AGV 底盘执行运动。 ⑧ 用户停止跟随 按键 → /udp_hw_cmd ROS PC → "stop follow" Jetson → active=False ROS PC → 停车 目标跟踪时，增加基于VFH算法的绕障能力 障碍物检测（基于深度图，不需要点云） Jetson 直接用 RealSense 深度帧做一个“简化版激光雷达”： 取深度图中间一行（或几行） 转成 3 个扇区：左 / 中 / 右 每个扇区取最小深度 判断是否 < 0.5m ┌──────────────┐ UDP ┌────────────────────┐ │ Jetson NX │ ───────────────► │ ROS PC │ │ (感知 + 障碍) │ │ (跟随 + 避障 + 控制) │ └──────┬───────┘ └──────────┬──────────┘ │ │ RealSense D435 │ 深度图 + 人体检测 │ │ │ 生成： │ x_offset │ depth │ front_blocked │ left_blocked │ right_blocked │ │ PID 跟随 + 避障修正 │ /cmd_vel │ AGV 底盘 改进1: 1,引入 “视野保护权重”。其核心逻辑是：越靠近视野边缘，避障转向的权限越低。 如果绕障必然会导致丢人，系统宁愿选择停车（刹停）而不是盲目转向。so,当人已经处于视野边缘（比如 𝑥_center=0.9），如果此时侧边感应器触发（比如右边蹭墙，要求向左撇），代码会通过 edge_factor 几乎关闭这个避障动作。因为**“不蹭墙”的重要性低于“不丢人”**。 2, “同向偏置避障” (Co-directional Avoidance)。 通过让避障转向的方向与跟随目标的方向保持一致，你可以让避障动作不仅不会把人“甩”出视野，反而可能把人往画面中心“带”。so,人偏左，优先选择左侧避障（避障力矩 +0.35）。结果：车向左大幅转动 +0.75。人会被瞬间拉回画面中心，不但没丢，跟随反而更稳了。 改进2: 实现“一旦锁定，绝不换人”,我们需要将逻辑改为“预测匹配制”： 建立验证门限（Validation Gate）：不再全图找人，只在卡尔曼滤波器预测的“下一帧位置”的一个极小半径内找人。 排他性锁定：只要在这个半径内找到了人，其他位置的所有候选者（哪怕离中心更近、长得更像人）全部直接过滤掉。 预测优先：如果没有直接重合的检测框，利用卡尔曼滤波的惯性继续“盲操”预测，直到目标再次出现在预测位置附近。 关键： 1,引入 GATING_THRESHOLD（验证门限）： 在锁定状态下，算法不再去计算全图候选人的得分。 它首先计算所有候选人与 卡尔曼滤波器预测的下一帧位置 的欧氏距离。 如果某人出现在 pred_nx 和 pred_dist 之外（比如距离差 > 0.4米 或 横向偏移跳变过大），则被视为“路人干扰”，即使他更靠近中心也会被忽略。 2,预测同步移动（Anchor Sync）： self.pred_nx 和 self.pred_dist 始终跟随卡尔曼滤波器的输出。 即使目标连续丢了 5 帧，门限也会随着惯性预测移动。当目标重新出现时，只要他还在预测的“势力范围”内，就能瞬间接续锁定，而不会去锁定路人。 3,横向稳定性优化： 在计算距离误差时：error = np.sqrt(((p['nx'] - self.pred_nx)*1.5)**2 + ...)。 给横向偏差乘了 1.5倍权重。这使得算法对横向跳变极其敏感。路人从侧边快速经过时，横向nx的变化率极大，远超门限，从而被完美过滤。 4,排他性策略： 只要门限内找到了匹配者（best_match），程序就会锁定该目标。这样即使画面中突然出现多个相似的人，只要第一锁定的目标没出意外，它就是唯一的控制源。 调试建议： 如果人走得非常快，车跟丢了：适度调大 GATING_THRESHOLD (如 0.6)。 如果多个人站得非常近，车还是换人了：适度调小 GATING_THRESHOLD (如 0.3)。 检测频率：确保 RealSense 的 FPS 稳定在 30 左右，卡尔曼滤波器的预测精度高度依赖于帧率的稳定性。 改进3: 将“自动绕障”降级为“安全避障停机”，能极大提高系统的确定性，防止 AGV 像“无头苍蝇”一样乱转。 针对你的三个需求，我们对感知逻辑和控制逻辑做如下重构： 感知端优化 (Jetson)：低位障碍物检测与“扫描区”精简 我们不再检测全屏，而是聚焦于画面底部的 25% - 40% 区域（对应地面障碍物），并模拟激光雷达的“扇区”概念。 感知逻辑修改点 (perception_yolov5_trt.py)： ROI 修正：取 img_h * 0.65 到 img_h * 0.9 之间的深度数据（避开 AGV 自身的车头边缘）。 宽度约束：AGV 宽 50cm，在 0.8m 处，对应的画面宽度大约是中间的 40% 区域。我们只需判断这块“前进走廊”是否干净。 控制端优化 (ROS)：停止前进，保持转向 控制逻辑修改点 (follow_controller_node.py)： 逻辑简化：如果 front_blocked 为真，直接将线速度 v 设为 0。 转向优先：即便线速度为 0，角速度 w 依然根据人的位置进行 PID 转动。 优势：当人绕过障碍物走开时，车会原地自转跟随人，一旦障碍物离开“前进走廊”，车又会自动恢复前进。 角度直方图的简化应用： ◦ 我们将画面横向切分为 10 个 Bin。这本质上就是一种简化的极坐标直方图。 ◦ 通过监控中间 4 个 Bin（bins_dist[3:7]），我们锁定了一个约 60cm 宽的“安全虚拟隧道”。只要这个隧道里有东西，线速度控制器就会关断。 建议操作 物理测试：找一个 40cm 高的纸箱放在车前 0.8m，人站在纸箱后 2m。观察 AGV 是否准确停下。 死区调整：如果发现车原地盯着人转动时太敏感（左右小幅震荡），可以将 abs(target.x_center) < 0.06 调大到 0.08 或 0.1。 观察 Jetson 终端：重点看 [LOCK] 日志。如果在人走动时反复出现 TARGET LOST 然后立刻 TARGET LOCKED，说明 GATING_THRESHOLD 设得太小了。 观察 ROS 终端：重点看 [SAFETY] 警告。如果人在空旷地带走车也报这个警，说明 get_obstacle_status 里的 ROI 选得太低（看地了），或者是 np.percentile 太敏感，可以调大一点。 解决 ID Switch（跳到背景坐着的人）： ◦ 深度硬过滤 (dist_diff > 0.7)：这是最有效的物理约束。坐着的人比你远 1.1 米，这超过了 0.7 米的门限，算法会直接将他判定为“干扰项”并剔除。 ◦ 深度加权 (dist_err * 3.0)：即使横向 𝑛𝑥 比较接近，由于深度差异巨大，坐着的人匹配得分会非常差。 2. 解决 2 米处无法锁定： ◦ 起步置信度下调 (0.25)：之前的 0.50 太严格了。2 米处只看得到腿的情况下，YOLO 通常只能给出 0.3-0.4 的分数。0.25 确保了在 2.13 米处也能稳稳锁定。 ◦ 形态学放宽 (aspect_ratio < 0.6)：步子迈大或视角倾斜时，检测框会变宽。0.6 的比例比 0.8 更能容忍这种变化，同时依然能挡住大部分扁平的桌子。 3. 解决 1.5 米处丢失： ◦ 远距离门限加固：在 1.5 米外，current_gating 保持在 0.8-1.0 的正常范围，配合深度约束，目标很难“逃出”锁定的势力范围。 ############################################ #Phase2 单纯依赖检测框 + 深度的跟随方案，在真实场景里天然不稳定：多人、遮挡、半身、腿部形变、光照变化都会让检测结果跳变，导致你现在的锁定逻辑再怎么优化也只能做到“勉强可用”。 要把可靠性从 70% → 95%+，必须从“检测驱动”升级到“检测 + 视觉跟踪融合”的架构。 方案：YOLO + 光流（Lucas–Kanade）持续跟踪（最稳、最轻量、最适合 Jetson） 核心思想 第 1 帧用 YOLO 找到目标,后续帧用光流 LK 跟踪腿部特征点,YOLO 只在光流失败时才重新检测,卡尔曼融合光流轨迹 + 深度; YOLO → 初始化特征点 ↓ LK 光流跟踪 → 更新目标位置 ↓ 深度采样 → 卡尔曼融合 ↓ UDP 输出 1.顶层架构总览 ┌──────────────────────────────┐ │ 遥控器 / 上位机 │ │ (FOLLOW_ME / STOP FOLLOW) │ └───────────────┬──────────────┘ │ UDP CMD ▼ ┌──────────────────────────────────────────────┐ │ Jetson 感知机 │ │ YOLO 初始化 + LK 光流跟踪 + 深度采样 + 卡尔曼 │ └───────────────┬──────────────────────────────┘ │ UDP 感知数据 ▼ ┌──────────────────────────────────────────────┐ │ ROS 控制器 │ │ PID 跟随 + 避障 + 状态机 + /cmd_vel 输出 │ └───────────────┬──────────────────────────────┘ │ ▼ ┌──────────────────────────────────────────────┐ │ Scout Mini 底盘 │ └──────────────────────────────────────────────┘ Jetson 感知端内部流程 ┌──────────────────────────────────────────────┐ │ RealSense D435 │ │ 同步 Color + Depth (30FPS) │ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ 帧预处理 │ │ - 对齐深度到彩色 │ │ - ROI 提取（腿部） │ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ 是否已锁定目标？ lock_id == -1 │ └───────────────┬──────────────┬──────────────┘ │否 │是 ▼ ▼ ┌────────────────┐ ┌──────────────────────┐ │ YOLO 检测人腿框 │ │ LK 光流跟踪特征点 │ └───────┬────────┘ └───────────┬──────────┘ │ │ ▼ ▼ ┌──────────────────────┐ ┌──────────────────────┐ │ 初始化特征点 p0 │ │ 更新特征点 p1 │ │ (Shi-Tomasi) │ │ (calcOpticalFlowPyrLK)│ └──────────┬───────────┘ └───────────┬──────────┘ │ │ ▼ ▼ ┌──────────────────────┐ ┌──────────────────────┐ │ 计算中心点 cx, cy │ │ 若 good_points < 20 →│ │ 计算归一化 nx │ │ 触发 YOLO 重检测 │ └──────────┬───────────┘ └───────────┬──────────┘ │ │ ▼ ▼ ┌──────────────────────────────────────────────┐ │ 深度采样（腿部 ROI） │ │ - 60%–80% 高度 │ │ - 中心窄条 │ │ - 物理一致性过滤（防止腿缝背景） │ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ 卡尔曼融合（nx + depth） │ │ - 预测 + 更新 │ │ - 遮挡时自动预测（0.3–0.5s 不丢人） │ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ 避障检测（走廊 ROI） │ │ - 左 / 中 / 右 10-bin 深度直方图 │ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ UDP 输出给 ROS │ │ {active, valid, x_offset, depth, blocked...} │ └──────────────────────────────────────────────┘ ROS 控制端流程 ┌──────────────────────────────────────────────┐ │ UDP 感知数据接收 │ │ - valid? │ │ - x_offset │ │ - depth │ │ - front/left/right_blocked │ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ 状态机（IDLE / FOLLOW / MANUAL）│ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ FOLLOW 模式控制 │ │ 1. 安全制动（depth < safe_dist） │ │ 2. PID 跟随（线速度 + 角速度） │ │ 3. 避障（front_blocked → v=0） │ │ 4. 速度限幅（0~0.5m/s, ±0.7rad/s） │ └───────────────┬──────────────────────────────┘ ▼ ┌──────────────────────────────────────────────┐ │ 发布 /cmd_vel │ └──────────────────────────────────────────────┘ tip:用 LK 的点云本身当 3D 采样面，而不是再造一个 2D 框去采样深度。 1. 引入“动态降级”机制 远距离 (Dist > 2.5m)：此时 LK 极不稳定，强制切换回 YOLO 模式。 近距离 (Dist < 2.5m)：激活 LK 跟踪。此时人体像素够大，LK 才能发挥“高频、丝滑”的优势。 2. 改进 LK 搜索与过滤 增大搜索窗口：将 winSize 从 (21, 21) 增大到 (31, 31)，应对 AGV 颠簸导致的画面跳变。 放宽特征点要求：将 good_min 下调至 8-10。只要有几个核心点在动，跟随就不该断。 自适应聚类：取消硬编码的 60px 半径，改为基于 ROI 大小的动态半径。 3. 增强 ROI 鲁棒性 如果“纯腿部”找不到点，自动向上扩展至“下半身”。 距离感知的跟踪策略：当目标距离 > 2.5m 时，强制使用 YOLO 逻辑，防止远距离特征点过稀导致 LK 漂移；当目标 < 2.5m 时开启高频 LK 跟踪。 动态 LK 聚类：_cluster_filter 现在根据目标的 ROI 宽度动态计算过滤半径，防止近距离转弯时点云被错误剔除。 鲁棒补点机制：LK 点数不足时，在当前点云的包围框（而非过时的初始化框）内进行补点。 容错处理：下调了 LK 的起步门槛（10个点），并增大了光流搜索窗口 winSize 以应对 AGV 的颠簸。 RealSense 安装在 60-80cm 的高度（约在成人的腰部到大腿位置），结合图片中人影巨大的情况，我们可以推断出目前系统失效的物理逻辑： 1. 物理矛盾分析 视野缺失：由于摄像头安装较高且离人很近（<1米），摄像头的视野中可能根本没有脚部和脚下的地板。 ROI 错位：你代码中的 _get_leg_box 取的是 YOLO 框的 40% - 100% (底部)。 在近距离下，YOLO 识别出的“人”可能只有下半身（头在画面外）。 此时框的“底部 100%”位置对应的是人的小腿或膝盖，而框内包含的大量像素实际上是人腿缝隙穿过去的远端地面或墙面。 中位数陷阱：当你用 np.median 取值时，如果背景地板的像素多于腿部像素，深度值会直接跳到 3.4 米（背景墙/地面的距离），从而触发“远距离降级”逻辑。 特征点“吸附”到了背景：当你经过门口时，LK 的一些特征点粘在了门框或白墙上，而你继续走动。 框被拉伸：因为 LK 会试图包容所有的特征点，所以框被拉得巨大（一部分点在门上，一部分点在你身上）。 采样失效：巨大的框里 80% 都是背景。当你取“最近 20%”时，如果背景中有一些由于光照产生的深度噪声（值为 0 或 极小值），就会导致输出 0.00m。 “语义尺度校准” (Semantic Scale Re-calibration)。 在 Pro v2.2 中，窗口大小是静态的，这意味着如果人从 3 米走近到 1 米，原本“合适”的采样窗口在近距离会变得相对太小（只采样到肚皮上一小块）；反之，如果人走远，窗口会变得相对太大（包含了大量背景）。 改进逻辑：动态语义锚点 (Dynamic Semantic Anchor) 并行推理：即使在 LK 锁定期间，YOLO 依然在后台运行。 位置校验 (Gating)：当 YOLO 检出新目标时，计算其中心点与当前 LK 跟踪中心点的距离。 高置信度更新：如果 YOLO 检出的目标与 LK 位置重合度高，且置信度（Confidence）大于设定阈值，则使用 EMA（指数移动平均） 算法平滑更新 lock_w 和 lock_h。 EMA 公式：lock_w = lock_w * (1 - α) + new_yolo_w * α (取 α = 0.2 α=0.2 )。这能防止因为单帧 YOLO 抖动导致的窗口突变。 动态语义校准 (EMA)：采样窗口大小不再固定，而是跟随 YOLO 的检测结果实时、平滑地缩放。 最近点优先采样：彻底解决高位安装（60-80cm）时拍到腿间地面导致深度突变到 3.4m 的问题。 自动存图系统：默认开启，每 2 秒保存一张包含所有调试信息（LK点、中心采样框、深度值）的图片到 ./debug_frames。 滞后模式切换：引入 LK_ACTIVATE_DIST 和 LK_FALLBACK_DIST 缓冲区 引入“蓝色检测框”： 在画面上会实时绘制蓝色细线框。如果蓝色框能套在你身上，说明坐标映射是对的，且 YOLO 看见了你。如果蓝色框在门上，说明 YOLO 误报了。 语义围栏 (Semantic Gating)： 解决“吸到门上”的问题：现在代码会检查：LK 跟踪的那个点（粉色框中心），附近 120 像素内有没有 YOLO 检测到的人。如果 LK 点在门上，而 YOLO 说人在左边，系统会发现 dist_to_yolo 很大，触发 [WARN] LK Drifted to Background，然后强制切回 YOLO 模式寻找你。 LK 初始化收缩： self.lk.init_from_box 的取值从原来的全框改成了中心 25% 区域。这确保了特征点只从你的裤子中心产生，极大减少了初始点落在门框边缘的几率。 比例系数硬编码校准： 明确使用了 hv[1] * 0.75。因为 480/640 = 0.75。这在 cv2.resize 拉伸模式下是最准确的。 
##分析代码有没有问题，如何解决，有没有更好的方案？

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Jetson Person-Following Perception Node (v3.1 - Industrial Grade + Obstacle Detection)
- Added: Obstacle detection (front/left/right_blocked)
- Added: Proper UDP message format with obstacle flags
- Optimized: NMS, Semantic Gating, 10th Percentile Depth, EMA Scaling
"""

import os, cv2, time, json, signal, socket
import numpy as np
import pyrealsense2 as rs
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# ============================================================
# 1. 配置参数
# ============================================================
DEFAULT_CFG = {
    "NAV_IP": "192.168.2.14",
    "NAV_PORT": 10000,
    "LISTEN_PORT": 9999,
    "INFER_FPS": 30,
    
    "MAX_FOLLOW_DIST": 5.0,
    "LK_FALLBACK_DIST": 3.5,   
    "LK_ACTIVATE_DIST": 2.5,
    
    "LOST_LIMIT": 20,           
    "CONF_THRESH": 0.40,        
    "NMS_THRESH": 0.45,         
    "EMA_ALPHA": 0.2,           
    
    "YOLO_THROTTLE_RATE": 3,    
    "SAVE_DEBUG_IMG": True,
}

# ============================================================
# 2. TensorRT 推理与 NMS
# ============================================================
class TRTInference:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings, self.stream = self._allocate_buffers()

    def _allocate_buffers(self):
        ins, outs, binds, stream = [], [], [], cuda.Stream()
        for i in range(self.engine.num_bindings):
            size = trt.volume(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            h = cuda.pagelocked_empty(size, dtype); d = cuda.mem_alloc(h.nbytes); binds.append(int(d))
            if self.engine.binding_is_input(i): ins.append({'host':h, 'device':d})
            else: outs.append({'host':h, 'device':d})
        return ins, outs, binds, stream

    def infer_and_nms(self, img, conf_threshold, nms_threshold):
        blob = cv2.resize(img, (640, 640))
        blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB).transpose((2, 0, 1)).astype(np.float32) / 255.0
        np.copyto(self.inputs[0]['host'], np.ascontiguousarray(blob).ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        self.context.execute_async_v2(self.bindings, self.stream.handle)
        cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)
        self.stream.synchronize()
        
        output = self.outputs[0]['host'].reshape(-1, 85)
        boxes, scores = [], []
        for det in output:
            score = det[4] * det[5]
            if score > conf_threshold:
                cx, cy, w, h = det[0], det[1], det[2], det[3]
                boxes.append([int(cx - w/2), int(cy - h/2), int(w), int(h)])
                scores.append(float(score))
        
        if not boxes: return []
        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, nms_threshold)
        final_hits = []
        if len(indices) > 0:
            for i in indices.flatten():
                b = boxes[i]
                final_hits.append([(b[0] + b[2]/2), (b[1] + b[3]/2) * 0.75, b[2], b[3] * 0.75])
        return final_hits

# ============================================================
# 3. LK 跟踪与滤波
# ============================================================
class LKTracker:
    def __init__(self):
        self.feature_params = dict(maxCorners=80, qualityLevel=0.05, minDistance=10, blockSize=7)
        self.lk_params = dict(winSize=(31, 31), maxLevel=3)
        self.reset()
    def reset(self): self.prev_gray = self.p0 = None
    def init_core(self, frame, cx, cy, w, h):
        cw, ch = int(w * 0.15), int(h * 0.15)
        x1, y1, x2, y2 = max(0,int(cx-cw)), max(0,int(cy-ch)), min(639,int(cx+cw)), min(479,int(cy+ch))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p0 = cv2.goodFeaturesToTrack(gray[y1:y2, x1:x2], mask=None, **self.feature_params)
        if p0 is None or len(p0) < 8: return False
        p0[:, 0, 0] += x1; p0[:, 0, 1] += y1
        self.prev_gray, self.p0 = gray, p0
        return True
    def track(self, frame):
        if self.p0 is None: return False, 0, 0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.p0, None, **self.lk_params)
        if p1 is None or st is None: return False, 0, 0
        good = p1[st.reshape(-1)==1].reshape(-1, 2)
        if len(good) < 6: return False, 0, 0
        for pt in good: cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0,255,0), -1)
        self.p0, self.prev_gray = good.reshape(-1, 1, 2), gray
        return True, float(np.mean(good[:, 0])), float(np.mean(good[:, 1]))

class KalmanTracker:
    def __init__(self, fps=30):
        dt = 1.0/fps; self.F = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]])
        self.H = np.array([[1,0,0,0],[0,1,0,0]]); self.P, self.Q, self.R = np.eye(4)*0.5, np.eye(4)*0.05, np.eye(2)*0.01
        self.X, self.init = np.zeros((4,1)), False
    def reset(self, nx, d): self.X = np.array([[nx],[d],[0.0],[0.0]]); self.init = True
    def update(self, nx, d):
        self.X = self.F @ self.X; self.P = self.F @ self.P @ self.F.T + self.Q
        K = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
        self.X += K @ (np.array([[nx],[d]]) - self.H @ self.X); self.P = (np.eye(4)-K@self.H) @ self.P
        return float(self.X[0,0]), float(self.X[1,0])
    def predict(self): self.X[2,0]*=0.9; self.X[3,0]*=0.9; self.X = self.F @ self.X; return float(self.X[0,0]), float(self.X[1,0])

# ============================================================
# 4. 主节点
# ============================================================
class JetsonPerceptionProV3:
    def __init__(self):
        self.cfg = DEFAULT_CFG
        self.trt = TRTInference("models/yolov5s_fp16.engine")
        self.lk = LKTracker(); self.kf = KalmanTracker()
        self.active, self.running, self.lock_id, self.lost_cnt = False, True, -1, 0
        self.pred_nx, self.pred_dist, self.lock_w, self.lock_h = 0.0, 0.0, 100, 200
        self.last_cx, self.frame_count = 320, 0
        self.save_dir = "./debug_frames"
        if not os.path.exists(self.save_dir): os.makedirs(self.save_dir)

        # RealSense
        self.pipeline = rs.pipeline(); profile = self.pipeline.start(rs.config())
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)

        self.sock_in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.sock_in.bind(('0.0.0.0', 9999)); self.sock_in.setblocking(False)
        self.sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
        signal.signal(signal.SIGINT, self._shutdown)
        print("✓ Tracker v3.1 Ready.")

    def _shutdown(self, s, f): self.running = False; os._exit(0)

    # ------------------ 避障子模块 ------------------
    def _get_obstacle_status(self, depth_data, img_h, img_w):
        # 取画面底部 70% - 95% 的区域判断地面障碍物
        roi_top, roi_bottom = int(img_h * 0.70), int(img_h * 0.95)
        depth_roi = depth_data[roi_top:roi_bottom, :] * self.depth_scale
        num_bins = 10
        bin_width = img_w // num_bins
        bins_dist = []
        for i in range(num_bins):
            sector = depth_roi[:, i * bin_width:(i + 1) * bin_width]
            valid = sector[(sector > 0.1) & (sector < 4.0)]
            if valid.size > 0:
                bins_dist.append(np.percentile(valid, 5))
            else:
                bins_dist.append(4.0)

        left_blocked = min(bins_dist[0:3]) < 0.5
        front_blocked = min(bins_dist[3:7]) < 0.85
        right_blocked = min(bins_dist[7:10]) < 0.5
        return left_blocked, front_blocked, right_blocked

    def _get_robust_depth_v2(self, depth_frame, cx, cy, w, h):
        depth_np = np.asanyarray(depth_frame.get_data())
        rw, rh = int(w * 0.4), int(h * 0.4)
        x1, x2, y1, y2 = max(0,int(cx-rw/2)), min(639,int(cx+rw/2)), max(0,int(cy-rh/2)), min(479,int(cy+rh/2))
        roi = depth_np[y1:y2, x1:x2]
        valid = roi[(roi > 150) & (roi < 10000)].astype(np.float32) * self.depth_scale
        if valid.size < 10: return 0.0
        d = float(np.percentile(valid, 10))
        if self.lock_id == 1 and abs(d - self.pred_dist) > 1.2: return self.pred_dist
        return d

    def run(self):
        last_send, last_log, last_save = 0, 0, 0
        while self.running:
            self.frame_count += 1
            frames = self.pipeline.wait_for_frames()
            aligned = self.align.process(frames)
            img = np.asanyarray(aligned.get_color_frame().get_data())
            depth_raw = np.asanyarray(aligned.get_depth_frame().get_data())
            
            # --- 避障检测 ---
            l_obs, f_obs, r_obs = self._get_obstacle_status(depth_raw, 480, 640)

            best_nx, best_dist = None, None
            try:
                data, _ = self.sock_in.recvfrom(1024)
                if "follow me" in data.decode().lower(): self.active = True
                elif "stop follow" in data.decode().lower(): self.active = False; self.lock_id = -1
            except: pass

            if self.active:
                run_yolo = (self.lock_id == -1) or (self.frame_count % self.cfg["YOLO_THROTTLE_RATE"] == 0)
                hits = self.trt.infer_and_nms(img, self.cfg["CONF_THRESH"], self.cfg["NMS_THRESH"]) if run_yolo else []
                
                if self.lock_id == 1:
                    ok, cx, cy = self.lk.track(img)
                    if ok and abs(cx - self.last_cx) > 80: ok = False # 瞬移检测
                    if ok:
                        gating = max(self.lock_w, self.lock_h) * 0.65
                        match = None
                        for h in hits:
                            if np.sqrt((cx-h[0])**2 + (cy-h[1])**2) < gating:
                                match = h; break
                        if not match and run_yolo: self.lock_id = -1; self.lk.reset()
                        else:
                            if match: self.lock_w, self.lock_h = self.lock_w*0.8+match[2]*0.2, self.lock_h*0.8+match[3]*0.2
                            d = self._get_robust_depth_v2(aligned.get_depth_frame(), cx, cy, self.lock_w, self.lock_h)
                            self.last_cx = cx
                            if 0.3 < d < self.cfg['MAX_FOLLOW_DIST']: best_nx, best_dist, self.lost_cnt = (cx-320)/320, d, 0
                            else: self.lost_cnt += 1
                    else: self.lost_cnt += 1

                if self.lock_id == -1 or self.lost_cnt > 10:
                    if hits:
                        c = min(hits, key=lambda x: abs(x[0]-320))
                        d = self._get_robust_depth_v2(aligned.get_depth_frame(), c[0], c[1], c[2], c[3])
                        if 0.3 < d < self.cfg['MAX_FOLLOW_DIST']:
                            self.lock_id, self.lost_cnt = 1, 0
                            self.lock_w, self.lock_h, self.last_cx = c[2], c[3], c[0]
                            self.kf.reset((c[0]-320)/320, d); self.lk.init_core(img, c[0], c[1], c[2], c[3])
                            best_nx, best_dist = (c[0]-320)/320, d

            v_send, f_nx, f_d = False, 0.0, 0.0
            if self.active and self.lock_id == 1:
                if best_nx is not None: f_nx, f_d = self.kf.update(best_nx, best_dist); v_send = True
                elif self.lost_cnt < self.cfg['LOST_LIMIT']: f_nx, f_d = self.kf.predict(); v_send = True
            
            self.pred_nx, self.pred_dist = f_nx, f_d
            now = time.time()
            if now - last_send >= (1.0/30):
                # 【恢复】UDP 完整报文格式
                msg = {
                    "active": bool(self.active),
                    "valid": bool(v_send),
                    "id": int(self.lock_id),
                    "x_offset": float(round(f_nx, 3)),
                    "depth": float(round(f_d, 3)),
                    "front_blocked": bool(f_obs),
                    "left_blocked": bool(l_obs),
                    "right_blocked": bool(r_obs),
                    "stamp": int(now * 1000)
                }
                self.sock_out.sendto(json.dumps(msg).encode(), (self.cfg['NAV_IP'], 10000))
                last_send = now

            # 绘制可视化调试
            if v_send:
                cv2.circle(img, (int(f_nx*320+320), 240), 15, (0, 255, 0), 2)
            # 绘制避障状态灯（左下/中下/右下）
            cols = [(0,255,0),(0,0,255)]
            cv2.circle(img, (40, 440), 10, cols[l_obs], -1)
            cv2.circle(img, (320, 440), 12, cols[f_obs], -1)
            cv2.circle(img, (600, 440), 10, cols[r_obs], -1)
            
            if self.cfg["SAVE_DEBUG_IMG"] and (now - last_save > 2.0):
                cv2.imwrite(f"{self.save_dir}/f_{int(now*1000)}.jpg", img); last_save = now
            cv2.imshow("Jetson v3.1", img); cv2.waitKey(1)

if __name__ == "__main__":
    JetsonPerceptionProV3().run()