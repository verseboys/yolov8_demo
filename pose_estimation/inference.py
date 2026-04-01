#!/usr/bin/env python3
"""
YOLOv8 姿态估计 - 推理脚本（姿态估计）
使用 YOLOv8-pose 进行人体关键点检测，可用于跌倒检测、动作识别等。
"""
import argparse
import cv2
import numpy as np
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv8 姿态估计 - 推理")
    parser.add_argument("--source", type=str, required=True, help="输入源：图片/视频/摄像头(0)")
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt", help="姿态估计模型")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--fall-detect", action="store_true", help="启用跌倒检测")
    parser.add_argument("--save", action="store_true", help="保存结果")
    parser.add_argument("--show", action="store_true", default=True, help="显示结果")
    return parser.parse_args()


def check_fall(keypoints):
    """
    简单的跌倒检测逻辑
    基于人体关键点的宽高比判断
    """
    if keypoints is None or len(keypoints) < 17:
        return False

    # 获取有效关键点
    valid = keypoints[keypoints[:, 2] > 0.5]  # 置信度 > 0.5
    if len(valid) < 5:
        return False

    # 计算边界框宽高比
    x_min, y_min = valid[:, 0].min(), valid[:, 1].min()
    x_max, y_max = valid[:, 0].max(), valid[:, 1].max()
    width = x_max - x_min
    height = y_max - y_min

    if height == 0:
        return False

    # 宽高比 > 1.5 可能是跌倒（水平躺倒）
    ratio = width / height
    return ratio > 1.5


def main():
    """主函数：姿态估计推理"""
    args = parse_args()

    print(f"📦 加载姿态模型: {args.model}")
    model = YOLO(args.model)

    # 判断是否为视频/摄像头
    is_video = args.source.isdigit() or args.source.endswith((".mp4", ".avi", ".mov"))

    if is_video:
        source = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"❌ 无法打开: {args.source}")
            return

        writer = None
        if args.save:
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter("output_pose.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        print("🚀 开始姿态估计... 按 q 退出")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, conf=args.conf, verbose=False)
            annotated = results[0].plot()

            # 跌倒检测
            if args.fall_detect and results[0].keypoints is not None:
                for kp in results[0].keypoints.data:
                    if check_fall(kp.cpu().numpy()):
                        cv2.putText(annotated, "⚠️ FALL DETECTED!", (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

            if writer:
                writer.write(annotated)
            if args.show:
                cv2.imshow("Pose Estimation", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    else:
        # 图片推理
        print(f"🔍 推理图片: {args.source}")
        results = model(args.source, conf=args.conf)
        annotated = results[0].plot()

        if args.fall_detect and results[0].keypoints is not None:
            for kp in results[0].keypoints.data:
                if check_fall(kp.cpu().numpy()):
                    print("⚠️ 检测到跌倒！")

        if args.save:
            cv2.imwrite("output_pose.jpg", annotated)
            print("💾 结果已保存: output_pose.jpg")
        if args.show:
            cv2.imshow("Pose Estimation", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    print("✅ 姿态估计完成！")


if __name__ == "__main__":
    main()
