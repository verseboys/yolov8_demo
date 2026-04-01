#!/usr/bin/env python3
"""
YOLOv8 人流统计与轨迹分析 - 推理脚本（人流/车流统计）
基于 YOLOv8 跟踪功能实现人流/车流统计和轨迹分析。
"""
import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv8 人流统计与轨迹分析 - 推理")
    parser.add_argument("--source", type=str, default="0", help="输入源：视频/摄像头")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="模型权重")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--classes", type=int, nargs="+", default=[0], help="统计类别 (0=人, 2=车)")
    parser.add_argument("--line-ratio", type=float, default=0.5, help="计数线位置比例")
    parser.add_argument("--save", action="store_true", help="保存结果")
    parser.add_argument("--show", action="store_true", default=True, help="显示结果")
    return parser.parse_args()


def main():
    """主函数：人流/车流统计与轨迹分析"""
    args = parse_args()

    print(f"📦 加载模型: {args.model}")
    model = YOLO(args.model)

    # 轨迹存储
    track_history = defaultdict(list)
    count_up = 0
    count_down = 0
    counted_ids = set()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ 无法打开: {args.source}")
        return

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    line_y = int(h * args.line_ratio)

    writer = None
    if args.save:
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        writer = cv2.VideoWriter("output_counting.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    print("🚀 开始统计... 按 q 退出")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 跟踪
        results = model.track(frame, persist=True, conf=args.conf,
                             classes=args.classes, verbose=False)

        # 绘制计数线
        cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 2)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # 记录轨迹
                track_history[track_id].append((cx, cy))
                if len(track_history[track_id]) > 50:
                    track_history[track_id] = track_history[track_id][-50:]

                # 越线计数
                if track_id not in counted_ids and len(track_history[track_id]) >= 2:
                    prev_y = track_history[track_id][-2][1]
                    if prev_y < line_y <= cy:
                        count_down += 1
                        counted_ids.add(track_id)
                    elif prev_y > line_y >= cy:
                        count_up += 1
                        counted_ids.add(track_id)

                # 绘制框和轨迹
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # 绘制轨迹线
                points = track_history[track_id]
                for i in range(1, len(points)):
                    cv2.line(frame, points[i-1], points[i], (230, 230, 230), 2)

        # 显示统计
        cv2.putText(frame, f"Up: {count_up}  Down: {count_down}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if writer:
            writer.write(frame)
        if args.show:
            cv2.imshow("People/Vehicle Counting", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"✅ 统计完成！上行: {count_up}, 下行: {count_down}")


if __name__ == "__main__":
    main()
