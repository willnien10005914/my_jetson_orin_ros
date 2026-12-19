#!/usr/bin/env python3
"""AI colorization node: predict colour for a (near-)grayscale camera.

Subscribes /image_raw, publishes /camera/colorized (bgr8) and
/colorize/stats (JSON). Toggled by Bool on /colorize/enable
(TRANSIENT_LOCAL), default OFF; the model is lazy-loaded on first
enable so it costs no memory while off (Jetson memory is tight).

Model: Zhang et al. ECCV 2016 colorization (Lab L -> predicted ab),
run with OpenCV DNN at 224x224. Weights (~130 MB caffemodel) are NOT
in git; fetch them once with colorize/download_model.sh into
colorize/models/. If weights are missing the node still publishes a
clearly-labelled heuristic fallback (source=fallback-heuristic) so
the web toggle never shows a dead topic, and stats say model_ready
=false with the reason.

Efficiency: inference every COLORIZE_EVERY frames (default 3); on
skipped frames the cached predicted chroma (ab) is re-applied to the
current full-resolution luminance, so motion stays sharp while the
model runs at ~1/3 rate. Display only: /camera/colorized must never
feed YOLO/DETR (predicted colours are guesses, not measurements).
AB-restorable: uncheck in web, or ab.sh restore-a.
"""

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

MODEL_DIR = Path(os.environ.get(
    "COLORIZE_MODEL_DIR", Path(__file__).resolve().parent / "models"))
PROTOTXT = MODEL_DIR / "colorization_deploy_v2.prototxt"
CAFFEMODEL = MODEL_DIR / "colorization_release_v2.caffemodel"
PTS_IN_HULL = MODEL_DIR / "pts_in_hull.npy"
EVERY = max(1, int(os.environ.get("COLORIZE_EVERY", "3")))
SATURATION = float(os.environ.get("COLORIZE_SATURATION", "1.0"))
INPUT_EDGE = 224

IMAGE_QOS = QoSProfile(
    # RELIABLE depth5: publisher is RELIABLE; BEST_EFFORT depth1 dropped to ~2.2Hz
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


class ColorizeNode(Node):
    def __init__(self):
        super().__init__("colorize")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.enabled = False
        self.model_ready = False
        self.loading = False
        self.source = "off"
        self.error = ""
        self.net = None
        self.seq = 0
        self.inferences = 0
        self.published = 0
        self.inference_ms = None
        self.camera_hz = None
        self.last_camera = None
        self.camera_times = []
        self.cached_ab = None  # predicted chroma at model resolution
        self.width = 0
        self.height = 0
        self.luma_before = None
        self.luma_after = None
        self.saturation_before = None
        self.saturation_after = None

        self.latest = None
        self.header = None
        self.create_subscription(Image, "/image_raw", self.on_image, IMAGE_QOS)
        self.create_subscription(Bool, "/colorize/enable", self.on_enable, ENABLE_QOS)
        self.image_pub = self.create_publisher(Image, "/camera/colorized", IMAGE_QOS)
        self.stats_pub = self.create_publisher(String, "/colorize/stats", 10)
        self.create_timer(0.5, self.publish_stats)
        threading.Thread(target=self.run_loop, daemon=True).start()
        self.get_logger().info("colorize node ready (default OFF, lazy model load)")

    # -- model ---------------------------------------------------------
    def load_model(self):
        try:
            missing = [p.name for p in (PROTOTXT, CAFFEMODEL, PTS_IN_HULL)
                       if not p.exists()]
            if missing:
                raise FileNotFoundError(
                    "model files missing: " + ",".join(missing) +
                    " (run colorize/download_model.sh)")
            net = cv2.dnn.readNetFromCaffe(str(PROTOTXT), str(CAFFEMODEL))
            pts = np.load(str(PTS_IN_HULL)).transpose().reshape(2, 313, 1, 1)
            net.getLayer(net.getLayerId("class8_ab")).blobs = [pts.astype(np.float32)]
            net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [
                np.full([1, 313], 2.606, dtype=np.float32)]
            cuda_ok = hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0
            backend = "cpu"
            if cuda_ok:
                try:
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
                    backend = "cuda-fp16"
                except Exception:
                    cuda_ok = False
            if not cuda_ok:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                backend = "cpu"
            # warm up once so the first real frame is not the slow one
            net.setInput(cv2.dnn.blobFromImage(
                np.zeros((INPUT_EDGE, INPUT_EDGE), np.float32)))
            net.forward()
            with self.lock:
                self.net = net
                self.model_ready = True
                self.source = f"zhang-eccv16-{backend}"
                self.error = ""
            self.get_logger().info(f"colorize model ready ({backend})")
        except Exception as exc:
            with self.lock:
                self.model_ready = False
                self.source = "fallback-heuristic"
                self.error = str(exc)
            self.get_logger().error(f"colorize model unavailable, fallback: {exc}")
        finally:
            self.loading = False

    def on_enable(self, msg):
        self.enabled = bool(msg.data)
        self.get_logger().info("colorize " + ("on" if self.enabled else "off"))
        if self.enabled and not self.model_ready and not self.loading:
            self.loading = True
            threading.Thread(target=self.load_model, daemon=True).start()
        if not self.enabled:
            with self.lock:
                self.cached_ab = None
                self.net = None; self.model_ready = False; self.source = 'off-unloaded'
            import gc; gc.collect()  # release RAM when disabled

    # -- inference -----------------------------------------------------
    def predict_ab(self, l_channel):
        """L (float32 0..100, full res) -> predicted ab at model res."""
        small = cv2.resize(l_channel, (INPUT_EDGE, INPUT_EDGE))
        blob = cv2.dnn.blobFromImage(small - 50.0)
        self.net.setInput(blob)
        ab = self.net.forward()[0].transpose(1, 2, 0)  # 56x56x2
        return ab.astype(np.float32)

    def heuristic_ab(self, frame_bgr, l_channel):
        """No-model fallback: amplify any residual chroma and add a
        gentle warm/cool split by luminance. Clearly not AI; stats
        report source=fallback-heuristic."""
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ab = (lab[:, :, 1:] - 128.0) * 2.5
        warm = np.clip((l_channel - 50.0) / 50.0, -1.0, 1.0)
        ab[:, :, 0] += warm * 6.0    # brighter -> warmer (a+)
        ab[:, :, 1] += warm * 10.0   # brighter -> yellower (b+)
        return cv2.resize(ab, (56, 56))

    def colorize(self, frame):
        h, w = frame.shape[:2]
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        luma = lab[:, :, 0] * 100.0 / 255.0
        self.luma_before = round(float(luma.mean()), 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self.saturation_before = round(float(hsv[:, :, 1].mean()), 1)
        # lift very dark luminance first, else predicted colour is invisible
        mean_l = float(luma.mean())
        if mean_l < 45.0:
            gamma = max(0.5, mean_l / 45.0)
            lut = np.array([min(255, int(255 * (i / 255.0) ** gamma))
                            for i in range(256)], dtype=np.uint8)
            lifted = cv2.LUT(frame, lut)
            lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB).astype(np.float32)
            luma = lab[:, :, 0] * 100.0 / 255.0

        run_model = (self.seq % EVERY == 0) or self.cached_ab is None
        if run_model:
            t0 = time.time()
            if self.model_ready and self.net is not None:
                ab_small = self.predict_ab(luma)
            else:
                ab_small = self.heuristic_ab(frame, luma)
            ms = (time.time() - t0) * 1000.0
            self.inference_ms = round(
                ms if self.inference_ms is None
                else 0.7 * self.inference_ms + 0.3 * ms, 1)
            self.inferences += 1
            with self.lock:
                self.cached_ab = ab_small
        else:
            with self.lock:
                ab_small = self.cached_ab

        ab = cv2.resize(ab_small, (w, h)) * SATURATION
        ab = ab - ab.mean(axis=(0,1), keepdims=True) * 0.7  # remove global colour cast (pure-blue fix)
        ab = np.clip(ab, -60.0, 60.0)
        out_lab = np.dstack((luma, ab)).astype(np.float32)
        out = cv2.cvtColor(out_lab, cv2.COLOR_Lab2BGR)
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        hsv_out = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        self.saturation_after = round(float(hsv_out[:, :, 1].mean()), 1)
        self.luma_after = round(
            float(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()), 1)
        return out

    def on_image(self, msg):
        now = time.time()
        self.camera_times.append(now)
        self.camera_times = [stamp for stamp in self.camera_times if now - stamp <= 2.0]
        if len(self.camera_times) >= 2:
            span = self.camera_times[-1] - self.camera_times[0]
            if span > 0:
                self.camera_hz = (len(self.camera_times) - 1) / span
        self.last_camera = now
        if not self.enabled:
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.error = str(exc)
            self.get_logger().error(f"colorize failed: {exc}")
            return
        with self.lock:
            self.latest = frame
            self.header = msg.header
            self.seq += 1
            self.height, self.width = frame.shape[:2]

    def run_loop(self):
        last_seq = -1
        while rclpy.ok():
            if not self.enabled:
                time.sleep(0.05)
                continue
            with self.lock:
                seq = self.seq
                frame = None if self.latest is None else self.latest.copy()
                header = self.header
            if frame is None or seq == last_seq:
                time.sleep(0.01)
                continue
            last_seq = seq
            try:
                out = self.colorize(frame)
                out_msg = self.bridge.cv2_to_imgmsg(out, encoding="bgr8")
                if header is not None:
                    out_msg.header = header
                out_msg.header.frame_id = "camera_colorized"
                self.image_pub.publish(out_msg)
                self.published += 1
                if self.error and self.model_ready:
                    self.error = ""
            except Exception as exc:
                self.error = str(exc)
                self.get_logger().error(f"colorize failed: {exc}")

    def publish_stats(self):
        with self.lock:
            payload = {
                "enabled": self.enabled,
                "model_ready": self.model_ready,
                "loading": self.loading,
                "source": self.source if self.enabled else "off",
                "model": "zhang-eccv16-colorization",
                "every_n_frames": EVERY,
                "saturation_boost": SATURATION,
                "camera_hz": None if self.camera_hz is None else round(self.camera_hz, 2),
                "inference_ms": self.inference_ms,
                "inferences": self.inferences,
                "published": self.published,
                "image_width": self.width,
                "image_height": self.height,
                "luma_before": self.luma_before,
                "luma_after": self.luma_after,
                "saturation_before": self.saturation_before,
                "saturation_after": self.saturation_after,
                "topic": "/camera/colorized",
                "note": "predicted colours are guesses; display only, never feeds YOLO/DETR",
                "error": self.error,
            }
        message = String()
        message.data = json.dumps(payload)
        self.stats_pub.publish(message)


def main():
    rclpy.init()
    node = ColorizeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
