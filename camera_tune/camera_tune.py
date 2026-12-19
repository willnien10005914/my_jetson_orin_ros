#!/usr/bin/env python3
"""Camera brightness, exposure, denoise, and edge enhancement."""

import json
import subprocess
import threading

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

DEVICE = "/dev/video0"
TARGET_LUMA = 116.0
BRIGHTNESS_CAP = 232
IMAGE_QOS = QoSProfile(
    # RELIABLE depth5: publisher is RELIABLE; BEST_EFFORT depth1 dropped to ~2.2Hz on Jetson
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
    durability=DurabilityPolicy.VOLATILE,
)


def v4l_set(name, value):
    result = subprocess.run(
        ["v4l2-ctl", "-d", DEVICE, "-c", f"{name}={int(value)}"],
        capture_output=True,
        text=True,
        timeout=3,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "v4l2-ctl failed").strip())


def v4l_get(name):
    result = subprocess.run(
        ["v4l2-ctl", "-d", DEVICE, "-C", name],
        capture_output=True,
        text=True,
        timeout=3,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "v4l2-ctl failed").strip())
    return int(result.stdout.strip().split(":")[-1].strip())


class CameraTune(Node):
    def __init__(self):
        super().__init__("camera_tune")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest = None
        self.auto = True
        self.grayscale = False
        self.edge = True
        self.auto_gray = False
        self.auto_enhance = False
        self.mean_luma = None
        self.contrast = None
        self.highlight = None
        self.scene = "unknown"
        self.error = ""
        self.brightness = v4l_get("brightness")
        self.exposure = v4l_get("exposure_time_absolute")
        self.gain = v4l_get("gain")
        self.sharpness = v4l_get("sharpness")
        try:
            v4l_set("auto_exposure", 1)
            v4l_set("sharpness", 190)
            self.sharpness = 190
        except Exception as exc:
            self.error = str(exc)
        self.create_subscription(String, "/camera/cmd", self.on_cmd, 10)
        self.create_subscription(Image, "/image_raw", self.on_image, IMAGE_QOS)
        self.stats_pub = self.create_publisher(String, "/camera/tune", 10)
        self.image_pub = self.create_publisher(Image, "/camera/enhanced", 10)
        self.create_timer(0.12, self.tick)
        self.get_logger().info("camera tune ready")

    def on_image(self, message):
        frame = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        with self.lock:
            self.latest = frame

    def on_cmd(self, message):
        try:
            command = json.loads(message.data)
            self.apply_command(command)
        except Exception as exc:
            self.error = str(exc)
            self.get_logger().error(self.error)

    def apply_command(self, command):
        if "auto" in command:
            self.auto = bool(command["auto"])
        if "grayscale" in command:
            self.grayscale = bool(command["grayscale"])
        if "edge" in command:
            self.edge = bool(command["edge"])
        manual = any(key in command for key in ("brightness", "exposure", "gain"))
        if manual:
            self.auto = False
        if "brightness" in command:
            value = max(0, min(255, int(command["brightness"])))
            v4l_set("brightness", value)
            self.brightness = value
        if "gain" in command:
            value = max(0, min(190, int(command["gain"])))
            v4l_set("gain", value)
            self.gain = value
        if "exposure" in command:
            v4l_set("auto_exposure", 1)
            value = max(1, min(10000, int(command["exposure"])))
            v4l_set("exposure_time_absolute", value)
            self.exposure = value
        self.error = ""

    def tick(self):
        with self.lock:
            frame = None if self.latest is None else self.latest.copy()
        if frame is None:
            self.publish_stats()
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        contrast = float(gray.std())
        highlight = int(gray.max())
        if mean < 70:
            scene = "dark"
        elif highlight >= 248 or mean > 165:
            scene = "bright"
        else:
            scene = "normal"
        self.mean_luma = round(mean, 1)
        self.contrast = round(contrast, 1)
        self.highlight = highlight
        self.scene = scene
        if self.auto:
            try:
                self.adjust(mean, highlight)
            except Exception as exc:
                self.error = str(exc)
        self.auto_gray = self.auto and not self.grayscale and mean < 28
        self.auto_enhance = self.auto or self.edge or self.grayscale or self.auto_gray
        output = self.render(frame, mean)
        message = self.bridge.cv2_to_imgmsg(output, encoding="bgr8")
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "camera"
        self.image_pub.publish(message)
        self.publish_stats()

    def render(self, frame, mean):
        den = cv2.bilateralFilter(frame, 5, 28, 28)
        if self.grayscale or self.auto_gray:
            gray = cv2.cvtColor(den, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
            sharp = cv2.addWeighted(gray, 1.45, blur, -0.45, 0)
            output = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
        else:
            output = self.enhance(den, mean)
        if self.edge:
            output = self.draw_edges(output)
        return output

    def enhance(self, frame, mean):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        light, green, blue = cv2.split(lab)
        values = light.astype(np.float32)
        # Keep the lamp from clipping, and lift a dark room without flattening it to gray.
        values = np.where(values > 190, 190 + (values - 190) * 0.42, values)
        if mean < 100:
            values *= 1.12
        light = np.clip(values, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        light = clahe.apply(light)
        color = cv2.cvtColor(cv2.merge((light, green, blue)), cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(color, (0, 0), 1.0)
        return cv2.addWeighted(color, 1.5, blur, -0.5, 0)

    def draw_edges(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 18, 52)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        output = frame.copy()
        mask = edges > 0
        tint = np.array([210, 230, 255], dtype=np.float32)
        output[mask] = (0.58 * output[mask] + 0.42 * tint).astype(np.uint8)
        return output

    def adjust(self, mean, highlight):
        v4l_set("auto_exposure", 1)
        if highlight >= 248 or mean > 145:
            if self.brightness > 150:
                self.brightness = max(120, self.brightness - 6)
                v4l_set("brightness", self.brightness)
            elif self.gain > 80:
                self.gain = max(40, self.gain - 8)
                v4l_set("gain", self.gain)
            elif self.exposure > 800:
                self.exposure = max(400, self.exposure - 400)
                v4l_set("exposure_time_absolute", self.exposure)
            return
        if mean >= TARGET_LUMA - 6:
            return
        if self.exposure < 10000:
            step = 500 if mean < 80 else 250
            self.exposure = min(10000, self.exposure + step)
            v4l_set("exposure_time_absolute", self.exposure)
            return
        if self.gain < 180:
            self.gain = min(180, self.gain + 6)
            v4l_set("gain", self.gain)
            return
        if self.brightness < BRIGHTNESS_CAP:
            self.brightness = min(BRIGHTNESS_CAP, self.brightness + 4)
            v4l_set("brightness", self.brightness)

    def publish_stats(self):
        payload = {
            "brightness": self.brightness,
            "brightness_min": 0,
            "brightness_max": 255,
            "exposure": self.exposure,
            "exposure_min": 1,
            "exposure_max": 10000,
            "gain": self.gain,
            "sharpness": self.sharpness,
            "auto": self.auto,
            "grayscale": self.grayscale,
            "edge": self.edge,
            "auto_gray": self.auto_gray,
            "auto_enhance": self.auto_enhance,
            "mean_luma": self.mean_luma,
            "contrast": self.contrast,
            "highlight": self.highlight,
            "scene": self.scene,
            "algorithm": "denoise + CLAHE + unsharp + Canny edge",
            "error": self.error,
        }
        message = String()
        message.data = json.dumps(payload)
        self.stats_pub.publish(message)


def main():
    rclpy.init()
    node = CameraTune()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
