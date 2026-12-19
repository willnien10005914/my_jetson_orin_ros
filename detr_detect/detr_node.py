#!/usr/bin/env python3
"""DETR object detection on the USB camera image, running on CUDA."""

import json
import threading
import time

import cv2
import rclpy
import torch
from cv_bridge import CvBridge
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from transformers import DetrForObjectDetection, DetrImageProcessor

MODEL_NAME = "facebook/detr-resnet-50"
INPUT_EDGE = 512  # B版試測, DETR預設關(self.enabled=False)
SCORE_THRESHOLD = 0.35
MAX_DETECTIONS = 20

IMAGE_QOS = QoSProfile(
    # RELIABLE depth5: publisher is RELIABLE; BEST_EFFORT depth1 dropped to ~2.2Hz on Jetson
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
    durability=DurabilityPolicy.VOLATILE,
)
ENABLE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


class DetrNode(Node):
    def __init__(self):
        super().__init__("detr_detect")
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
        self.precision = "fp16" if self.device == "cuda" else "fp32"
        self.input_edge = INPUT_EDGE

        self.create_subscription(Image, "/image_raw", self.on_image, IMAGE_QOS)
        self.create_subscription(Bool, "/detr/enable", self.on_enable, ENABLE_QOS)
        self.stats_pub = self.create_publisher(String, "/detr/stats", 10)
        self.create_timer(0.2, self.publish_stats)

        if self.device != "cuda":
            self.error = "CUDA is not available"
            self.get_logger().error(self.error)
        else:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            threading.Thread(target=self.load_and_run, daemon=True).start()

    def load_and_run(self):
        try:
            self.get_logger().info(f"loading {MODEL_NAME} on {self.device} {self.precision}")
            self.processor = DetrImageProcessor.from_pretrained(
                MODEL_NAME,
                size={"shortest_edge": self.input_edge, "longest_edge": self.input_edge},
            )
            model = DetrForObjectDetection.from_pretrained(MODEL_NAME)
            model = model.to(self.device).half().eval()
            self.model = model
            self.warmup()
            self.ready = True
            self.get_logger().info("DETR ready")
            self.loop()
        except Exception as exc:
            self.error = str(exc)
            self.get_logger().error(f"DETR failed to start: {exc}")

    def warmup(self):
        blank = PILImage.new("RGB", (640, 480))
        self.infer_pil(blank, 640, 480, record=False)
        with self.lock:
            self.detections = []
        self.infer_times.clear()
        torch.cuda.synchronize()

    def on_enable(self, msg):
        self.enabled = bool(msg.data)
        self.get_logger().info("DETR overlay " + ("on" if self.enabled else "off"))
        if not self.enabled:
            with self.lock:
                self.detections = []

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

    def loop(self):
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
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = PILImage.fromarray(rgb)
                self.infer_pil(image, frame.shape[1], frame.shape[0], record=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.error = "CUDA out of memory"
                self.get_logger().error(self.error)
                time.sleep(0.5)
            except Exception as exc:
                self.error = str(exc)
                self.get_logger().error(f"inference failed: {exc}")
                time.sleep(0.2)

    def infer_pil(self, image, width, height, record):
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=torch.float16)
        model_inputs = {"pixel_values": pixel_values}
        if "pixel_mask" in inputs:
            model_inputs["pixel_mask"] = inputs["pixel_mask"].to(self.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            outputs = self.model(**model_inputs)
        end.record()
        torch.cuda.synchronize()
        elapsed_ms = float(start.elapsed_time(end))
        outputs.logits = outputs.logits.float()
        outputs.pred_boxes = outputs.pred_boxes.float()
        class_probs = outputs.logits.softmax(-1)[0, :, :-1]
        class_score, class_id = class_probs.max(dim=-1)
        best_index = int(class_score.argmax())
        best_id = int(class_id[best_index])
        labels_by_id = self.model.config.id2label
        raw_best = {
            "label": labels_by_id.get(best_id, labels_by_id.get(str(best_id), str(best_id))),
            "score": round(float(class_score[best_index]), 3),
        }
        processed = self.processor.post_process_object_detection(
            outputs,
            target_sizes=[(height, width)],
            threshold=SCORE_THRESHOLD,
        )[0]
        detections = []
        best = None
        scores = processed["scores"].tolist()
        labels = processed["labels"].tolist()
        boxes = processed["boxes"].tolist()
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        for index in order[:MAX_DETECTIONS]:
            label_id = int(labels[index])
            labels_by_id = self.model.config.id2label
            label = labels_by_id.get(label_id, labels_by_id.get(str(label_id), str(label_id)))
            x1, y1, x2, y2 = boxes[index]
            item = {
                "label": label,
                "score": round(float(scores[index]), 3),
                "box": [
                    round(max(0.0, float(x1)), 1),
                    round(max(0.0, float(y1)), 1),
                    round(min(float(width), float(x2)), 1),
                    round(min(float(height), float(y2)), 1),
                ],
            }
            if best is None:
                best = item
            if item["score"] >= SCORE_THRESHOLD:
                detections.append(item)
        if not record:
            return
        now = time.time()
        self.infer_times.append(now)
        self.infer_times = [stamp for stamp in self.infer_times if now - stamp <= 3.0]
        detr_fps = None
        if len(self.infer_times) >= 2:
            span = self.infer_times[-1] - self.infer_times[0]
            if span > 0:
                detr_fps = (len(self.infer_times) - 1) / span
        previous_ms = self.on["inference_ms"]
        smoothed_ms = elapsed_ms if previous_ms is None else (0.7 * previous_ms + 0.3 * elapsed_ms)
        with self.lock:
            self.detections = detections
            self.best = raw_best
            self.width = width
            self.height = height
            self.error = ""
            if detr_fps is not None:
                self.on["fps"] = round(detr_fps, 2)
            self.on["inference_ms"] = round(smoothed_ms, 1)
            if self.camera_hz is not None:
                self.on["camera_hz"] = round(self.camera_hz, 2)

    def publish_stats(self):
        with self.lock:
            payload = {
                "enabled": self.enabled,
                "model_ready": self.ready,
                "device": self.device,
                "model": MODEL_NAME,
                "precision": self.precision,
                "input_edge": self.input_edge,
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
    node = DetrNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
