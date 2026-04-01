#!/usr/bin/env python3
"""
YOLOv8 通用目标检测 - 推理脚本
使用 YOLOv8 (Ultralytics) 进行通用目标检测，性能更优、API 更简洁。
"""
import argparse
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv8 通用目标检测 - 推理")
    parser.add_argument("--source", type=str, required=True, help="输入源：图片/视频路径 / 摄像头编号(0) / 目录")
    parser.add_argument("--model", type=str, default="runs/train/exp/weights/best.pt", help="模型权重路径")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图片大小")
    parser.add_argument("--device", type=str, default="", help="推理设备 (cpu/0)")
    parser.add_argument("--save", action="store_true", help="保存结果")
    parser.add_argument("--show", action="store_true", default=True, help="显示结果")
    parser.add_argument("--save-txt", action="store_true", help="保存检测结果为 txt")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="过滤类别")
    return parser.parse_args()


def main():
    """主函数：执行 YOLOv8 推理"""
    args = parse_args()

    print(f"📦 加载模型: {args.model}")
    model = YOLO(args.model)

    print(f"🔍 开始推理...")
    print(f"   输入: {args.source}")
    print(f"   置信度阈值: {args.conf}")

    results = model(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device if args.device else None,
        show=args.show,
        save=args.save,
        save_txt=args.save_txt,
        classes=args.classes,
    )

    # 打印结果统计
    for i, r in enumerate(results):
        print(f"  图片 {i+1}: 检测到 {len(r.boxes)} 个目标")
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = model.names[cls_id]
            print(f"    - {cls_name}: {conf:.2f}")

    print("✅ 推理完成！")


if __name__ == "__main__":
    main()
