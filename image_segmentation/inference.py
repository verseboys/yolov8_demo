#!/usr/bin/env python3
"""
YOLOv8 图像分割 - 推理脚本（实例分割）
使用 YOLOv8-seg 进行实例分割，将目标精确抠出来而不只是画框。
"""
import argparse
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv8 图像分割 - 推理")
    parser.add_argument("--source", type=str, required=True, help="输入源：图片/视频/摄像头(0)/目录")
    parser.add_argument("--model", type=str, default="yolov8n-seg.pt", help="分割模型权重")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="过滤类别")
    parser.add_argument("--save", action="store_true", help="保存结果")
    parser.add_argument("--show", action="store_true", default=True, help="显示结果")
    parser.add_argument("--save-txt", action="store_true", help="保存分割掩码为 txt")
    return parser.parse_args()


def main():
    """主函数：实例分割推理"""
    args = parse_args()

    print(f"📦 加载分割模型: {args.model}")
    model = YOLO(args.model)

    print(f"🔍 开始分割推理...")
    print(f"   输入: {args.source}")
    results = model(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        classes=args.classes,
        show=args.show,
        save=args.save,
        save_txt=args.save_txt,
    )

    # 打印结果统计
    for i, r in enumerate(results):
        print(f"  图片 {i+1}: 检测到 {len(r.boxes)} 个目标")
        if r.masks is not None:
            print(f"    分割掩码数: {len(r.masks)}")

    print("✅ 分割推理完成！")


if __name__ == "__main__":
    main()
