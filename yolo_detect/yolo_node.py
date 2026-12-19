#!/usr/bin/env python3
"""YOLO object detection on the USB camera image, running on CUDA."""

import json
import threading
import time
from pathlib import Path

import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from ultralytics import YOLO

MODEL_PATH = Path("/home/jetson/my_robot/yolo_detect/yolo11n.pt")
INPUT_EDGE = 640
SCORE_THRESHOLD = 0.35
MAX_DETECTIONS = 20

IMAGE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    durability=DurabilityPolicy.VOLATILE,
)
ENABLE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


class YoloNode(Node):
    def __init__(self):
        super().__init__("yolo_detect")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.enabled = False
        self.ready = False
        self.latest = None
        self.seq = 0
        self.width = 0
        self.height = 0
        self.detections = []
        self.best = None
        self.error = ""
        self.camera_hz = None
        self.last_camera = None
        self.off = {"camera_hz": None, "fps": None}
        self.on = {"camera_hz": None, "fps": None, "inference_ms": None}
        self.infer_times = []
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.create_subscription(Image, "/image_raw", self.on_image, IMAGE_QOS)
        self.create_subscription(Bool, "/yolo/enable", self.on_enable, ENABLE_QOS)
        self.stats_pub = self.create_publisher(String, "/yolo/stats", 10)
        self.create_timer(0.2, self.publish_stats)
        if self.device != "cuda":
            self.error = "CUDA is not available"
            self.get_logger().error(self.error)
        else:
            threading.Thread(target=self.load_and_run, daemon=True).start()

    def load_and_run(self):
        try:
            self.get_logger().info(f"loading {MODEL_PATH} on cuda")
            self.model = YOLO(str(MODEL_PATH))
            self.ready = True
            self.get_logger().info("yolo ready")
        except Exception as exc:
            self.error = str(exc)
            self.get_logger().error(self.error)
            return
        last_seq = -1
        while rclpy.ok():
            if not self.enabled:
                time.sleep(0.05)
                continue
            with self.lock:
                seq = self.seq
                frame = None if self.latest is None else self.latest.copy()
            if frame is None or seq == last_seq:
                time.sleep(0.01)
                continue
            last_seq = seq
            try:
                self.infer(frame)
            except Exception as exc:
                self.error = str(exc)
                self.get_logger().error(self.error)

    def on_enable(self, msg):
        self.enabled = bool(msg.data)
        self.get_logger().info("YOLO overlay " + ("on" if self.enabled else "off"))
        if not self.enabled:
            with self.lock:
                self.detections = []
                self.best = None

    def on_image(self, msg):
        now = time.time()
        if self.last_camera is not None:
            dt = now - self.last_camera
            if dt > 0:
                instant = min(1.0 / dt, 30.0)  # clamp burst dt, honest camera_hz
                self.camera_hz = instant if self.camera_hz is None else (0.8 * self.camera_hz + 0.2 * instant)
                if self.enabled:
                    self.on["camera_hz"] = round(self.camera_hz, 2)
                else:
                    self.off["camera_hz"] = round(self.camera_hz, 2)
                    self.off["fps"] = round(self.camera_hz, 2)
        self.last_camera = now
        if not self.enabled or not self.ready:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        with self.lock:
            self.latest = frame
            self.seq += 1
            self.height, self.width = frame.shape[:2]

    def infer(self, frame):
        height, width = frame.shape[:2]
        started = time.time()
        results = self.model.predict(
            frame,
            imgsz=INPUT_EDGE,
            device=0,
            verbose=False,
            conf=SCORE_THRESHOLD,
        )
        torch.cuda.synchronize()
        elapsed_ms = (time.time() - started) * 1000.0
        detections = []
        best = None
        if results:
            boxes = results[0].boxes
            names = results[0].names
            if boxes is not None:
                order = sorted(range(len(boxes)), key=lambda index: float(boxes.conf[index]), reverse=True)
                for index in order[:MAX_DETECTIONS]:
                    x1, y1, x2, y2 = [float(value) for value in boxes.xyxy[index].tolist()]
                    label_id = int(boxes.cls[index])
                    item = {
                        "label": names.get(label_id, str(label_id)),
                        "score": round(float(boxes.conf[index]), 3),
                        "box": [
                            round(max(0.0, x1), 1),
                            round(max(0.0, y1), 1),
                            round(min(float(width), x2), 1),
                            round(min(float(height), y2), 1),
                        ],
                    }
                    detections.append(item)
                    if best is None:
                        best = item
        now = time.time()
        self.infer_times.append(now)
        self.infer_times = [stamp for stamp in self.infer_times if now - stamp <= 3.0]
        fps = None
        if len(self.infer_times) >= 2:
            span = self.infer_times[-1] - self.infer_times[0]
            if span > 0:
                fps = (len(self.infer_times) - 1) / span
        previous_ms = self.on["inference_ms"]
        smoothed_ms = elapsed_ms if previous_ms is None else (0.7 * previous_ms + 0.3 * elapsed_ms)
        with self.lock:
            self.detections = detections
            self.best = best
            self.width = width
            self.height = height
            self.error = ""
            if fps is not None:
                self.on["fps"] = round(fps, 2)
            self.on["inference_ms"] = round(smoothed_ms, 1)
            if self.camera_hz is not None:
                self.on["camera_hz"] = round(self.camera_hz, 2)

    def publish_stats(self):
        with self.lock:
            payload = {
                "enabled": self.enabled,
                "model_ready": self.ready,
                "device": self.device,
                "model": "yolo11n",
                "precision": "fp16" if getattr(self,"device","cpu")=="cuda" else "fp32",
                "input_edge": INPUT_EDGE,
                "active": "on" if self.enabled else "off",
                "off": dict(self.off),
                "on": dict(self.on),
                "detections": list(self.detections) if self.enabled else [],
                "best": self.best if self.enabled else None,
                "image_width": self.width,
                "image_height": self.height,
                "error": self.error,
            }
        message = String()
        message.data = json.dumps(payload)
        self.stats_pub.publish(message)


def main():
    rclpy.init()
    node = YoloNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
