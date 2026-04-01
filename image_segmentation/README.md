# YOLOv8 图像分割

使用 YOLOv8-seg 进行实例分割，将目标精确抠出来而不只是画框。

## 环境配置

```bash
# 1. 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# 2. 安装依赖
pip install -r requirements.txt
```

## 数据集准备

**推荐数据集：** COCO-seg / 自定义分割数据集

### 数据集目录结构

```
datasets/
├── images/
│   ├── train/    # 训练图片
│   └── val/      # 验证图片
└── labels/
    ├── train/    # 训练标注（YOLO 格式: class x_center y_center width height）
    └── val/      # 验证标注
```

### 标注工具推荐
- [LabelImg](https://github.com/heartexlabs/labelImg) - 经典标注工具
- [Roboflow](https://roboflow.com/) - 在线标注 + 数据增强
- [CVAT](https://cvat.org/) - 功能强大的在线标注平台

## 训练

```bash
# 基本训练
python train.py --data ./data/dataset.yaml --model yolov8n.pt --epochs 100 --batch 16

# 使用 GPU
python train.py --data ./data/dataset.yaml --model yolov8n.pt --epochs 100 --batch 16 --device 0

# 恢复训练
python train.py --data ./data/dataset.yaml --model yolov8n.pt --epochs 100 --resume --batch 16
```

### 训练参数说明
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data` | 数据集配置文件 | `./data/dataset.yaml` |
| `--model` | 预训练模型 | `yolov8n-seg.pt` |
| `--epochs` | 训练轮数 | 100 |
| `--batch` | 批量大小 | 16 |

## 推理/测试

```bash
# 图片推理
python inference.py --source ./test_images/ --model runs/train/exp/weights/best.pt

# 视频推理
python inference.py --source video.mp4

# 摄像头实时推理
python inference.py --source 0
```

## 分割说明

与普通目标检测（画框）不同，实例分割会输出每个目标的像素级掩码，可以将目标精确"抠出来"。

分割推理：
```bash
python inference.py --source image.jpg --model yolov8n-seg.pt --save
```

## 预期效果

- 训练 100 epochs 后，mAP@0.5 通常可达 **0.7+**（取决于数据集质量）
- 推理速度：GPU 上可达 **30+ FPS**，CPU 约 **5-15 FPS**
- 建议使用 GPU 训练（NVIDIA GTX 1060 以上）

## 项目结构

```
image_segmentation/
├── README.md           # 本文件
├── train.py            # 训练脚本
├── inference.py        # 推理脚本
├── requirements.txt    # 依赖包
├── data/
│   └── dataset.yaml    # 数据集配置
├── datasets/           # 数据集目录（需自行准备）
└── runs/               # 训练/推理结果（自动生成）
```

## 参考资料

- [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- [COCO 数据集](https://cocodataset.org/)
