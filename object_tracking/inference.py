#!/usr/bin/env python3
"""
YOLOv8 + ByteTrack 目标跟踪 - 推理脚本（目标跟踪）
使用 YOLOv8 内置跟踪器（ByteTrack/BoT-SORT）实现多目标跟踪。
"""
import argparse
import cv2
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv8 + ByteTrack 目标跟踪 - 推理")
    parser.add_argument("--source", type=str, default="0", help="输入源：视频/摄像头")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="模型权重")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="跟踪器配置 (bytetrack.yaml / botsort.yaml)")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="过滤类别")
    parser.add_argument("--save", action="store_true", help="保存结果视频")
    parser.add_argument("--show", action="store_true", default=True, help="显示结果")
    return parser.parse_args()


def main():
    """主函数：YOLOv8 目标跟踪"""
    args = parse_args()

    print(f"📦 加载模型: {args.model}")
    model = YOLO(args.model)

    # 使用内置跟踪器
    print(f"🚀 开始跟踪... 跟踪器: {args.tracker}")
    results = model.track(
        source=args.source,
        tracker=args.tracker,
        conf=args.conf,
        classes=args.classes,
        show=args.show,
        save=args.save,
        stream=True,
    )

    # 处理结果
    for r in results:
        if r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
            print(f"  当前跟踪目标数: {len(ids)}, IDs: {ids.tolist()}")

    print("✅ 跟踪完成！")


if __name__ == "__main__":
    main()
