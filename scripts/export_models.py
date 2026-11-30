#!/usr/bin/env python3
"""Helper utility to export YOLOv8n/YOLOv5n to ONNX (opset=12) compatible with OpenCV 4.5.4 DNN."""

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="Input Ultralytics PyTorch weights (e.g. yolov8n.pt)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Square input resolution for fast >=10 Hz CPU inference (default: 320)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version (12 required by OpenCV 4.5.4 on Ubuntu 22.04)",
    )
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "Error: 'ultralytics' is not installed in the current Python environment.\n"
            "Install it in a virtualenv (`pip install ultralytics onnx onnxsim`) and re-run:\n"
            f"  python3 {Path(__file__).name} --weights {args.weights} --imgsz {args.imgsz} --opset {args.opset}",
            file=sys.stderr,
        )
        return 1

    model = YOLO(args.weights)
    exported_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
        dynamic=False,
    )
    print(f"Successfully exported OpenCV-DNN compatible ONNX model to: {exported_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

