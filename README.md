# YOLOv8 Demo 项目集合

> 基于 [Ultralytics YOLOv8](https://docs.ultralytics.com/) 的实时目标检测应用 Demo

## 📁 项目列表

| 项目 | 说明 | 路径 |
|------|------|------|
| 🎯 通用目标检测 | 更快更准的目标检测 | `object_detection/` |
| 👤 人脸检测 | 人脸检测，API 更简洁 | `face_detection/` |
| 🚗 车辆检测 | 智能交通系统 | `vehicle_detection/` |
| 📹 安防监控 | 智能安防，区域警戒 | `security_monitoring/` |
| 🏭 工业缺陷检测 | 高精度工业质检 | `industrial_inspection/` |
| 🔄 目标跟踪 | 内置 ByteTrack/BoT-SORT | `object_tracking/` |
| 👥 人流/车流统计 | 轨迹分析 + 越线计数 | `people_counting/` |
| 🎭 图像分割 | 实例分割（像素级） | `image_segmentation/` |
| 🏃 姿态估计 | 人体关键点 + 跌倒检测 | `pose_estimation/` |
| 🏷️ 图像分类 | 图像分类任务 | `classification/` |

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/verseboys/yolov8_demo.git
cd yolov8_demo

# 2. 安装依赖
pip install -r requirements.txt

# 3. 进入感兴趣的项目
cd object_detection

# 4. 训练
python train.py --data ./data/dataset.yaml --model yolov8n.pt --epochs 50

# 5. 推理
python inference.py --source ./test_images/ --model runs/train/exp/weights/best.pt
```

## 🔧 环境要求

- Python >= 3.8
- PyTorch >= 1.7.0
- CUDA（推荐，用于 GPU 加速）

## ⚙️ 技术说明

- 基于 `ultralytics` 包（`pip install ultralytics`）
- API 简洁，一行代码即可完成训练/推理
- 内置 ByteTrack/BoT-SORT 跟踪器，无需外部库
- 支持检测、分割、姿态估计、分类四大任务
- 所有代码包含中文注释

## ✨ YOLOv8 独有功能

### 🎭 图像分割 (`image_segmentation/`)
像素级实例分割，将目标精确抠出来而不只是画框。

### 🏃 姿态估计 (`pose_estimation/`)
检测人体 17 个关键点，支持跌倒检测（`--fall-detect`）。

### 🔄 内置目标跟踪 (`object_tracking/`)
无需安装额外库，一行代码启动跟踪：
```python
results = model.track(source="video.mp4", tracker="bytetrack.yaml")
```

## 📊 与 YOLOv5 的区别

| 特性 | [YOLOv5](https://github.com/verseboys/yolov5_demo) | YOLOv8 (本仓库) |
|------|--------|--------|
| 安装方式 | git clone 源码 | `pip install ultralytics` |
| API | 命令行 + torch.hub | Python API (更简洁) |
| 实例分割 | ❌ | ✅ |
| 姿态估计 | ❌ | ✅ |
| 内置跟踪 | ❌ (需 DeepSORT) | ✅ (ByteTrack) |
| 速度 | 快 | 更快 |
| 精度 | 高 | 更高 |

👉 YOLOv5 版本：https://github.com/verseboys/yolov5_demo

## 📝 License

MIT License
