#!/usr/bin/env python3
"""
YOLOv8 + ByteTrack 目标跟踪 - 训练脚本
使用 YOLOv8 内置跟踪器（ByteTrack/BoT-SORT）实现多目标跟踪。
"""
import argparse
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv8 + ByteTrack 目标跟踪 - 训练")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="预训练模型")
    parser.add_argument("--data", type=str, default="./data/dataset.yaml", help="数据集配置文件路径")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch", type=int, default=16, help="批量大小")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图片大小")
    parser.add_argument("--device", type=str, default="", help="训练设备 (cpu/0/0,1)")
    parser.add_argument("--project", type=str, default="runs/train", help="结果保存目录")
    parser.add_argument("--name", type=str, default="exp", help="实验名称")
    parser.add_argument("--patience", type=int, default=50, help="早停耐心值")
    parser.add_argument("--resume", action="store_true", help="恢复上次训练")
    return parser.parse_args()


def main():
    """主函数：启动 YOLOv8 训练"""
    args = parse_args()

    # 加载模型
    print(f"📦 加载模型: {args.model}")
    model = YOLO(args.model)

    # 开始训练
    print(f"🚀 开始训练...")
    print(f"   任务: detect")
    print(f"   数据集: {args.data}")
    print(f"   训练轮数: {args.epochs}")
    print(f"   批量大小: {args.batch}")
    print(f"   图片大小: {args.imgsz}")

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device if args.device else None,
        project=args.project,
        name=args.name,
        patience=args.patience,
        resume=args.resume,
    )

    print(f"✅ 训练完成！结果保存在 {args.project}/{args.name}")
    return results


if __name__ == "__main__":
    main()
