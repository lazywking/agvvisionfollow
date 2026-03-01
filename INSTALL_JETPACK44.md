# JetPack 4.4 安装指南

## 环境信息

**你的环境**：
- 硬件：Jetson Xavier
- JetPack：4.4
- CUDA：10.2
- TensorRT：7.1.3
- Python：3.6
- cuDNN：8.0

## 安装步骤

### 1. 检查环境

```bash
# 检查 JetPack 版本
cat /etc/nv_tegra_release

# 检查 Python 版本
python3 --version  # 应该是 3.6.x

# 检查 CUDA
nvcc --version  # 应该是 10.2

# 检查 TensorRT
python3 -c "import tensorrt; print(tensorrt.__version__)"  # 应该是 7.1.x
```

### 2. 安装依赖包

```bash
# 进入项目目录
cd /path/to/detectandtracker

# 安装 Python 依赖
pip3 install -r requirements.txt

# 如果遇到 numpy 版本冲突
pip3 install numpy==1.19.4 --force-reinstall
```

### 3. 安装 RealSense SDK

```bash
# 添加 Intel RealSense 仓库
sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-key F6E65AC044F831AC80A06380C8B3A55A6F3EFCDE
sudo add-apt-repository "deb https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main"

# 安装
sudo apt-get update
sudo apt-get install librealsense2-utils librealsense2-dev

# 安装 Python 绑定
pip3 install pyrealsense2==2.45.0
```

### 4. 准备 YOLO 模型

```bash
# 创建模型目录
mkdir -p models

# 将 YOLOv5 TensorRT 引擎放入 models 目录
# 引擎文件名：yolov5s_fp16.engine
# 注意：必须使用 TensorRT 7.1 转换的引擎
```

### 5. 测试安装

```bash
# 运行测试脚本
python3 test_tracker.py

# 如果测试通过，启动感知节点
python3 perception_node_v4.py
```

## 常见问题

### Q1: ImportError: No module named 'tensorrt'

**原因**：TensorRT Python 绑定未正确安装

**解决**：
```bash
# 检查 TensorRT 路径
ls /usr/lib/python3.6/dist-packages/ | grep tensorrt

# 如果没有，手动添加到 PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/usr/lib/python3.6/dist-packages
```

### Q2: numpy 版本冲突

**原因**：JetPack 4.4 预装的 numpy 版本可能与新版本冲突

**解决**：
```bash
pip3 install numpy==1.19.4 --force-reinstall
```

### Q3: OpenCV 版本问题

**原因**：JetPack 4.4 自带 OpenCV 4.1.1

**解决**：优先使用系统版本
```bash
# 卸载 pip 安装的 opencv
pip3 uninstall opencv-python

# 使用系统 OpenCV
python3 -c "import cv2; print(cv2.__version__)"
```

### Q4: RealSense 相机无法识别

**解决**：
```bash
# 检查相机连接
rs-enumerate-devices

# 如果没有设备，检查 USB 权限
sudo usermod -a -G video $USER
# 重新登录后生效
```

## 性能优化

### 1. 启用最大性能模式

```bash
# 设置为最大性能模式
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2. 调整配置参数

在 `perception_node_v4.py` 中：
```python
CONFIG = {
    "TRACK_THRESH": 0.5,  # 降低阈值提高检测率
    "FPS": 30,            # 保持 30fps
    ...
}
```

## 下一步

安装完成后，参考 `README_v4.md` 了解使用方法。
