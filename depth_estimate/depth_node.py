#!/usr/bin/env python3
"""Monocular relative depth. A USB camera has no metric depth sensor."""

import json
import threading
import time

import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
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


class DepthNode(Node):
    def __init__(self):
        super().__init__("depth_estimate")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.enabled = False
        self.ready = False
        self.latest = None
        self.seq = 0
        self.depth = None
        self.click = None
        self.pending_click = None
        self.error = ""
        self.inference_ms = None
        self.fps = None
        self.infer_times = []
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.create_subscription(Image, "/image_raw", self.on_image, IMAGE_QOS)
        self.create_subscription(Bool, "/depth/enable", self.on_enable, ENABLE_QOS)
        self.create_subscription(String, "/depth/click", self.on_click, 10)
        self.image_pub = self.create_publisher(Image, "/depth/image", 10)
        self.stats_pub = self.create_publisher(String, "/depth/stats", 10)
        self.create_timer(0.25, self.publish_stats)
        if self.device != "cuda":
            self.error = "CUDA is not available"
        else:
            threading.Thread(target=self.load_and_run, daemon=True).start()

    def load_and_run(self):
        try:
            self.get_logger().info(f"loading {MODEL_NAME}")
            self.processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
            self.model = AutoModelForDepthEstimation.from_pretrained(MODEL_NAME).to(self.device).eval()
            self.ready = True
            self.get_logger().info("depth ready")
        except Exception as exc:
            self.error = str(exc)
            self.get_logger().error(self.error)
            return
        last_seq = -1
        last_run = 0.0
        while rclpy.ok():
            with self.lock:
                click = self.pending_click
                seq = self.seq
                frame = None if self.latest is None else self.latest.copy()
                enabled = self.enabled
            if frame is None or (not enabled and click is None):
                time.sleep(0.05)
                continue
            if click is None and seq == last_seq and time.time() - last_run < 0.3:
                time.sleep(0.02)
                continue
            last_seq = seq
            last_run = time.time()
            try:
                depth = self.infer(frame)
                sample = self.sample(depth, click) if click is not None else self.click
                color = self.colorize(depth)
                message = self.to_image(color)
                message.header.stamp = self.get_clock().now().to_msg()
                message.header.frame_id = "camera"
                self.image_pub.publish(message)
                with self.lock:
                    self.depth = depth
                    if click is not None:
                        self.click = sample
                        self.pending_click = None
                    self.error = ""
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                self.get_logger().error(self.error)

    def on_image(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        with self.lock:
            self.latest = frame
            self.seq += 1

    def on_enable(self, msg):
        self.enabled = bool(msg.data)
        self.get_logger().info("depth layer " + ("on" if self.enabled else "off"))

    def on_click(self, msg):
        try:
            click = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.error = str(exc)
            return
        with self.lock:
            self.pending_click = click

    def infer(self, frame):
        height, width = frame.shape[:2]
        image = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        started = time.time()
        with torch.inference_mode():
            outputs = self.model(**inputs)
            predicted = outputs.predicted_depth
        torch.cuda.synchronize()
        elapsed_ms = (time.time() - started) * 1000.0
        depth = torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        ).squeeze().float().cpu().numpy()
        now = time.time()
        self.infer_times.append(now)
        self.infer_times = [stamp for stamp in self.infer_times if now - stamp <= 3.0]
        if len(self.infer_times) >= 2:
            span = self.infer_times[-1] - self.infer_times[0]
            if span > 0:
                self.fps = round((len(self.infer_times) - 1) / span, 2)
        previous = self.inference_ms
        self.inference_ms = round(elapsed_ms if previous is None else (0.7 * previous + 0.3 * elapsed_ms), 1)
        return depth

    def sample(self, depth, click):
        height, width = depth.shape
        x = int(max(0, min(width - 1, round(float(click.get("x", 0))))))
        y = int(max(0, min(height - 1, round(float(click.get("y", 0))))))
        low = float(np.percentile(depth, 2))
        high = float(np.percentile(depth, 98))
        span = max(1e-6, high - low)
        point = float(depth[y, x])
        relative = max(0.0, min(100.0, (point - low) / span * 100.0))
        nearer = float((depth > point).mean() * 100.0)
        box = click.get("box")
        box_relative = None
        if isinstance(box, list) and len(box) == 4:
            x1 = int(max(0, min(width - 1, box[0])))
            y1 = int(max(0, min(height - 1, box[1])))
            x2 = int(max(x1 + 1, min(width, box[2])))
            y2 = int(max(y1 + 1, min(height, box[3])))
            region = depth[y1:y2, x1:x2]
            if region.size:
                median = float(np.median(region))
                box_relative = round(max(0.0, min(100.0, (median - low) / span * 100.0)), 1)
        return {
            "x": x,
            "y": y,
            "label": click.get("label") or "",
            "relative": round(relative, 1),
            "nearer_percent": round(nearer, 1),
            "object_relative": box_relative,
            "note": "單目相對深度，數字越大越近，不是公尺",
        }

    def to_image(self, frame):
        message = Image()
        message.height, message.width = frame.shape[:2]
        message.encoding = "bgr8"
        message.is_bigendian = 0
        message.step = int(message.width * 3)
        message.data = np.ascontiguousarray(frame).tobytes()
        return message

    def colorize(self, depth):
        low = float(np.percentile(depth, 2))
        high = float(np.percentile(depth, 98))
        scaled = np.clip((depth - low) / max(1e-6, high - low), 0, 1)
        gray = (scaled * 255).astype(np.uint8)
        return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

    def publish_stats(self):
        with self.lock:
            payload = {
                "enabled": self.enabled,
                "model_ready": self.ready,
                "model": MODEL_NAME,
                "device": self.device,
                "inference_ms": self.inference_ms,
                "fps": self.fps,
                "click": self.click,
                "metric": False,
                "error": self.error,
            }
        message = String()
        message.data = json.dumps(payload)
        self.stats_pub.publish(message)


def main():
    rclpy.init()
    node = DepthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
