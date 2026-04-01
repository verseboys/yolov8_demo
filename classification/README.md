# YOLOv8 图像分类

使用 YOLOv8-cls 进行图像分类任务。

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

**推荐数据集：** ImageNet 子集 / 自定义分类数据集

### 数据集目录结构（分类任务，无需 YAML）

```
datasets/cls/
├── train/
│   ├── class1/
│   │   ├── img1.jpg
│   │   └── ...
│   └── class2/
└── val/
    ├── class1/
    └── class2/
```

### 标注工具推荐
- [LabelImg](https://github.com/heartexlabs/labelImg) - 经典标注工具
- [Roboflow](https://roboflow.com/) - 在线标注 + 数据增强
- [CVAT](https://cvat.org/) - 功能强大的在线标注平台

## 训练

一键训练命令：

```bash
python train.py --data ./datasets/cls --model yolov8n-cls.pt --epochs 100 --batch 16
```

```bash
# 基本训练
python train.py --data ./datasets/cls --model yolov8n-cls.pt --epochs 100 --batch 16

# 使用 GPU
python train.py --data ./datasets/cls --model yolov8n-cls.pt --epochs 100 --batch 16 --device 0

# 恢复训练
python train.py --data ./datasets/cls --model yolov8n-cls.pt --epochs 100 --resume --batch 16
```

### 训练参数说明
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data` | 分类数据集目录 | `./datasets/cls` |
| `--model` | 预训练模型 | `yolov8n-cls.pt` |
| `--epochs` | 训练轮数 | 100 |
| `--batch` | 批量大小 | 16 |

## 推理/测试

```bash
# 图片推理
python inference.py --source ./test_images/ --model runs/train/exp/weights/best.pt


python inference.py --source ./test_images/ --model runs/calssfiy/runs/train/exp/weights/best.pt

# 视频推理
python inference.py --source video.mp4

# 摄像头实时推理
python inference.py --source 0
```

## 预期效果

- 训练 100 epochs 后，mAP@0.5 通常可达 **0.7+**（取决于数据集质量）
- 推理速度：GPU 上可达 **30+ FPS**，CPU 约 **5-15 FPS**
- 建议使用 GPU 训练（NVIDIA GTX 1060 以上）

## 项目结构

```
classification/
├── README.md           # 本文件
├── train.py            # 训练脚本
├── inference.py        # 推理脚本
├── requirements.txt    # 依赖包
├── data/
│   └── README.txt      # 数据目录说明
├── datasets/           # 分类数据集目录（train/val 按类别分文件夹）
└── runs/               # 训练/推理结果（自动生成）
```

## 参考资料

- [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- [COCO 数据集](https://cocodataset.org/)
