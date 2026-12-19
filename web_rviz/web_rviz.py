#!/usr/bin/env python3
"""Web RViz: browse ROS 2 topics and open a message or camera image."""

import json
import os
import queue
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

HOST = "0.0.0.0"
PORT = 8090
STREAM_INTERVAL = 0.04
STREAM_WIDTH, STREAM_HEIGHT, JPEG_QUALITY = 960, 720, 70
MAX_LIST_ITEMS = 16

IMAGE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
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


def truncate(value, depth=0):
    if depth > 8:
        return "..."
    if isinstance(value, dict):
        return {str(key): truncate(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_LIST_ITEMS:
            hidden = len(value) - MAX_LIST_ITEMS
            head = [truncate(item, depth + 1) for item in value[:MAX_LIST_ITEMS]]
            head.append(f"... {hidden} more items ...")
            return head
        return [truncate(item, depth + 1) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    if isinstance(value, str) and len(value) > 500:
        return value[:500] + "..."
    return value


def stamp_dict(stamp):
    return {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)}


class TopicCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.topics = []
        self.latest = {}

    def set_topics(self, topics):
        with self.lock:
            self.topics = topics

    def get_topics(self):
        with self.lock:
            return list(self.topics)

    def update(self, name, payload):
        with self.lock:
            current = self.latest.get(name, {})
            current.update(payload)
            current["received_at"] = time.time()
            self.latest[name] = current

    def get(self, name):
        with self.lock:
            item = self.latest.get(name)
            return None if item is None else dict(item)


class WebRviz(Node):
    def __init__(self, cache):
        super().__init__("web_rviz")
        self.cache = cache
        self.bridge = CvBridge()
        self.watched = {}
        self.commands = queue.Queue()
        self.enable_pub = self.create_publisher(Bool, "/detr/enable", ENABLE_QOS)
        self.mode_pub = self.create_publisher(String, "/system/mode", 10)
        self.camera_pub = self.create_publisher(String, "/camera/cmd", 10)
        self.detr_enabled = False

    def refresh_graph(self):
        topics = []
        for name, types in self.get_topic_names_and_types():
            publishers = []
            try:
                infos = self.get_publishers_info_by_topic(name)
            except Exception:
                infos = []
            for info in infos:
                publishers.append(
                    {
                        "node": f"{info.node_namespace.rstrip('/')}/{info.node_name}".replace("//", "/"),
                        "type": info.topic_type,
                    }
                )
            if name.startswith("/camera"):
                kind = "camera"
            elif name.startswith("/system"):
                kind = "system"
            elif name.startswith("/detr"):
                kind = "detr"
            elif any(type_name.endswith("/Image") for type_name in types):
                kind = "image"
            else:
                kind = "message"
            topics.append(
                {
                    "name": name,
                    "types": list(types),
                    "kind": kind,
                    "publishers": publishers,
                    "publisher_count": len(publishers),
                }
            )
        topics.sort(key=lambda item: (item["kind"] != "image", item["name"]))
        self.cache.set_topics(topics)

    def ensure_subscription(self, name):
        if name in self.watched:
            return
        match = next((item for item in self.cache.get_topics() if item["name"] == name), None)
        if match is None or not match["types"]:
            self.refresh_graph()
            match = next((item for item in self.cache.get_topics() if item["name"] == name), None)
        if match is None or not match["types"]:
            return
        type_name = match["types"][0]
        message_type = get_message(type_name)
        qos = ENABLE_QOS if name == "/detr/enable" else IMAGE_QOS
        subscription = self.create_subscription(
            message_type,
            name,
            lambda msg, topic=name, type_name=type_name: self.on_message(topic, type_name, msg),
            qos,
        )
        self.watched[name] = subscription
        self.get_logger().info(f"watching {name} [{type_name}]")

    def on_message(self, name, type_name, msg):
        now = time.time()
        previous = self.cache.get(name) or {}
        count = int(previous.get("count", 0)) + 1
        previous_at = previous.get("received_at")
        hz = previous.get("hz")
        if previous_at:
            dt = now - previous_at
            if dt > 0:
                instant = 1.0 / dt
                hz = instant if hz is None else (0.8 * hz + 0.2 * instant)
        payload = {
            "name": name,
            "type": type_name,
            "kind": "image" if type_name.endswith("/Image") else "message",
            "count": count,
            "hz": None if hz is None else round(hz, 2),
        }
        if isinstance(msg, String) and name in ("/detr/stats", "/system/stats", "/camera/tune"):
            try:
                payload["detail"] = json.loads(msg.data)
            except json.JSONDecodeError as exc:
                payload["detail"] = {"error": str(exc), "data": msg.data}
            if name.startswith("/detr"):
                payload["kind"] = "detr"
            elif name.startswith("/system"):
                payload["kind"] = "system"
            else:
                payload["kind"] = "camera"
        elif isinstance(msg, Image):
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                if frame.shape[1] > STREAM_WIDTH:
                    frame = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT), interpolation=cv2.INTER_AREA)
                payload["quality"] = quality_score(frame)
                ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok:
                    payload["jpeg"] = encoded.tobytes()
            except Exception as exc:
                payload["error"] = str(exc)
            payload["detail"] = {
                "header": {
                    "stamp": stamp_dict(msg.header.stamp),
                    "frame_id": msg.header.frame_id,
                },
                "height": int(msg.height),
                "width": int(msg.width),
                "encoding": msg.encoding,
                "is_bigendian": int(msg.is_bigendian),
                "step": int(msg.step),
                "data": f"<{len(msg.data)} bytes>",
            }
        else:
            try:
                payload["detail"] = truncate(message_to_ordereddict(msg))
            except Exception as exc:
                payload["detail"] = {"error": str(exc)}
        self.cache.update(name, payload)

    def pump(self):
        while not self.commands.empty():
            command = self.commands.get()
            if isinstance(command, tuple) and command[0] == "detr":
                enabled = bool(command[1])
                message = Bool()
                message.data = enabled
                self.detr_enabled = enabled
                self.enable_pub.publish(message)
                continue
            if isinstance(command, tuple) and command[0] == "system":
                message = String()
                message.data = str(int(command[1]))
                self.mode_pub.publish(message)
                continue
            if isinstance(command, tuple) and command[0] == "camera":
                message = String()
                message.data = json.dumps(command[1])
                self.camera_pub.publish(message)
                continue
            name = command[1] if isinstance(command, tuple) else command
            try:
                self.ensure_subscription(name)
            except Exception as exc:
                self.get_logger().error(f"could not subscribe to {name}: {exc}")
                self.cache.update(name, {"name": name, "error": str(exc), "kind": "message"})


def quality_score(frame):
    # Lightweight VLM-style judge: blur/exposure/noise/contrast on a thumbnail.
    # Runs on 320px gray so it does not drag FPS; a real VLM can be polled
    # low-frequency via JETSON_VLM_CMD later (model choice needs approval).
    small = cv2.resize(frame, (320, 240))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luma = float(gray.mean()); contrast = float(gray.std())
    score = max(0, min(100, blur / 4 + contrast - abs(luma - 128) / 3))
    verdict = "清楚" if score >= 60 else "尚可" if score >= 35 else "模糊/曝光不佳"
    return {"score": round(score, 1), "blur_var": round(blur, 1), "luma": round(luma, 1), "contrast": round(contrast, 1), "verdict": verdict}

CACHE = TopicCache()
NODE = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if self.path.startswith("/stream.mjpg"):
            return
        super().log_message(fmt, *args)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._bytes(200, "text/html; charset=utf-8", PAGE.encode())
            return
        if parsed.path == "/api/topics":
            self._json(200, {"topics": CACHE.get_topics()})
            return
        if parsed.path == "/api/detr":
            self._json(200, detr_state())
            return
        if parsed.path == "/api/system":
            self._json(200, system_state())
            return
        if parsed.path == "/api/camera":
            self._json(200, camera_state())
            return
        if parsed.path == "/api/humanlike":
            self._json(200, humanlike_state())
            return
        if parsed.path == "/api/ab":
            self._json(200, ab_state())
            return
        if parsed.path == "/api/topic":
            name = parse_qs(parsed.query).get("name", [""])[0]
            if not name:
                self._json(400, {"error": "missing topic name"})
                return
            NODE.commands.put(name)
            item = CACHE.get(name) or {}
            self._json(200, public_item(item, name))
            return
        if parsed.path == "/snapshot.jpg":
            name = parse_qs(parsed.query).get("name", ["/image_raw"])[0]
            NODE.commands.put(name)
            jpeg = wait_jpeg(name, 3.0)
            if jpeg is None:
                self._json(404, {"error": "no image yet", "topic": name})
                return
            self._bytes(200, "image/jpeg", jpeg, extra={"Cache-Control": "no-store"})
            return
        if parsed.path == "/stream.mjpg":
            name = parse_qs(parsed.query).get("name", [""])[0]
            if not name:
                self._json(400, {"error": "missing topic name"})
                return
            self._stream(name)
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/detr", "/api/system", "/api/camera", "/api/humanlike", "/api/ab"):
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid json"})
            return
        if parsed.path == "/api/detr":
            NODE.commands.put(("detr", bool(body.get("enabled"))))
            time.sleep(0.15)
            self._json(200, detr_state())
            return
        if parsed.path == "/api/system":
            try:
                mode_id = int(body.get("mode"))
            except (TypeError, ValueError):
                self._json(400, {"error": "mode must be an integer"})
                return
            NODE.commands.put(("system", mode_id))
            time.sleep(0.2)
            self._json(200, system_state())
            return
        if parsed.path == "/api/humanlike":
            self._json(200, set_humanlike(bool(body.get("enabled"))))
            return
        if parsed.path == "/api/ab":
            self._json(200, run_ab(str(body.get("action", ""))))
            return
        command = {}
        for key in ("brightness", "exposure", "gain"):
            if key in body and body[key] is not None:
                command[key] = int(body[key])
        for key in ("auto", "grayscale", "edge"):
            if key in body:
                command[key] = bool(body[key])
        NODE.commands.put(("camera", command))
        time.sleep(0.2)
        self._json(200, camera_state())

    def _stream(self, name):
        NODE.commands.put(name)
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                jpeg = wait_jpeg(name, 2.0)
                if jpeg is None:
                    time.sleep(0.2)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                time.sleep(STREAM_INTERVAL)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self._bytes(code, "application/json", body, extra={"Cache-Control": "no-store"})

    def _bytes(self, code, content_type, body, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


def public_item(item, name):
    published = {key: value for key, value in item.items() if key != "jpeg"}
    published.setdefault("name", name)
    published["has_image"] = bool(item.get("jpeg"))
    return published


HUMANLIKE_DIR = Path("/home/jetson/humanlike")
PINGGY_LOG = HUMANLIKE_DIR / ".runtime" / "web-rviz-pinggy.log"
PINGGY_PROC = None
HUMANLIKE_LOCK = threading.Lock()
HUMANLIKE_ERROR = ""


def user_env():
    env = os.environ.copy()
    env["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"
    return env


def systemctl_user(*args, timeout=40):
    return subprocess.run(
        ["systemctl", "--user", *args],
        env=user_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def service_active(name):
    result = systemctl_user("is-active", name, timeout=8)
    return result.stdout.strip() == "active"


def pinggy_url():
    try:
        text = PINGGY_LOG.read_text(errors="ignore")
    except OSError:
        return ""
    matches = re.findall(r"https://[a-z0-9.-]+\.run\.pinggy-free\.link", text)
    return matches[-1] if matches else ""


def pinggy_running():
    return PINGGY_PROC is not None and PINGGY_PROC.poll() is None


def humanlike_state():
    web = service_active("humanlike-web.service")
    llama = service_active("humanlike-llama.service")
    url = pinggy_url() if pinggy_running() else ""
    return {
        "enabled": web and llama,
        "web": web,
        "llama": llama,
        "pinggy": pinggy_running(),
        "url": url,
        "error": HUMANLIKE_ERROR,
    }


def port_open(port):
    result = subprocess.run(
        ["bash", "-lc", f"ss -ltn | grep -q ':{port} '"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def start_pinggy():
    global PINGGY_PROC
    if pinggy_running() and pinggy_url() and port_open(8080):
        return pinggy_url()
    stop_pinggy()
    PINGGY_LOG.parent.mkdir(parents=True, exist_ok=True)
    PINGGY_LOG.write_text("")
    log = open(PINGGY_LOG, "ab")
    PINGGY_PROC = subprocess.Popen(
        ["bash", str(HUMANLIKE_DIR / "pinggy.sh")],
        cwd=str(HUMANLIKE_DIR),
        stdout=log,
        stderr=subprocess.STDOUT,
        env=user_env(),
    )
    deadline = time.time() + 20
    while time.time() < deadline:
        url = pinggy_url()
        if url:
            return url
        if PINGGY_PROC.poll() is not None:
            break
        time.sleep(0.4)
    return pinggy_url()


def stop_pinggy():
    global PINGGY_PROC
    if PINGGY_PROC is not None and PINGGY_PROC.poll() is None:
        PINGGY_PROC.terminate()
        try:
            PINGGY_PROC.wait(timeout=5)
        except subprocess.TimeoutExpired:
            PINGGY_PROC.kill()
    PINGGY_PROC = None
    subprocess.run(["pkill", "-f", "free.pinggy.io"], capture_output=True, text=True)


def set_humanlike(enabled):
    global HUMANLIKE_ERROR
    with HUMANLIKE_LOCK:
        HUMANLIKE_ERROR = ""
        try:
            if enabled:
                systemctl_user("start", "humanlike-llama.service")
                systemctl_user("start", "humanlike-search.service")
                systemctl_user("start", "humanlike-web.service")
                deadline = time.time() + 40
                while time.time() < deadline and not port_open(8080):
                    time.sleep(0.4)
                if not port_open(8080):
                    raise RuntimeError("humanlike 還沒在 8080 埠啟動")
                url = start_pinggy()
                if not url:
                    HUMANLIKE_ERROR = "Pinggy 連結還沒出來"
            else:
                stop_pinggy()
                systemctl_user("stop", "humanlike-web.service")
                systemctl_user("stop", "humanlike-llama.service")
        except Exception as exc:
            HUMANLIKE_ERROR = str(exc)
        return humanlike_state()


AB_SCRIPT = Path(__file__).resolve().parent.parent / "ab.sh"
def ab_state():
    try:
        out = subprocess.run(["bash", str(AB_SCRIPT), "status"], capture_output=True, text=True, timeout=20)
        return {"ok": out.returncode == 0, "output": (out.stdout + out.stderr)[-2000:]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
def run_ab(action):
    if action not in ("backup-a", "sync-b", "restore-a", "restart-ros", "new-pinggy"):
        return {"ok": False, "error": "unknown action"}
    try:
        out = subprocess.run(["bash", str(AB_SCRIPT), action], capture_output=True, text=True, timeout=180)
        return {"ok": out.returncode == 0, "action": action, "output": (out.stdout + out.stderr)[-3000:]}
    except Exception as exc:
        return {"ok": False, "action": action, "error": str(exc)}

def camera_state():
    item = CACHE.get("/camera/tune") or {}
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    return dict(detail)


def system_state():
    item = CACHE.get("/system/stats") or {}
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    return dict(detail)


def detr_state():
    item = CACHE.get("/detr/stats") or {}
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    detail = dict(detail)
    if NODE is not None:
        detail["requested"] = NODE.detr_enabled
    detail.setdefault("enabled", False)
    return detail


def wait_jpeg(name, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        item = CACHE.get(name) or {}
        jpeg = item.get("jpeg")
        if jpeg:
            return jpeg
        time.sleep(0.05)
    return None


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Web RViz</title>
<style>
  :root {
    --bg: #12161c;
    --panel: #1b212b;
    --line: #2c3542;
    --text: #e7edf5;
    --muted: #93a0b3;
    --accent: #3dd6c6;
    --image: #f0b429;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    height: auto;
    overflow-y: auto;
    background: var(--bg);
    color: var(--text);
    font: 14px/1.4 "Segoe UI", sans-serif;
  }
  header {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 0 18px;
    border-bottom: 1px solid var(--line);
    background: #161b22;
  }
  header h1 { font-size: 16px; margin: 0; letter-spacing: 0.04em; }
  header span { color: var(--muted); }
  main { display: grid; grid-template-columns: 320px 1fr; min-height: calc(100vh - 160px); }
  aside, section { min-height: 0; }
  aside { border-right: 1px solid var(--line); overflow: auto; background: #151a21; }
  .topic {
    width: 100%;
    text-align: left;
    border: 0;
    border-bottom: 1px solid var(--line);
    background: transparent;
    color: inherit;
    padding: 12px 14px;
    cursor: pointer;
  }
  .topic strong { display: block; font-weight: 600; }
  .topic em { color: var(--muted); font-style: normal; font-size: 12px; }
  .topic small { color: var(--accent); }
  .topic.image small { color: var(--image); }
  .topic.detr small { color: #c084fc; }
  .topic.system small { color: #7dd3fc; }
  .topic.camera small { color: #f0b429; }
  .sys {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 16px;
    align-items: center;
    padding: 8px 18px 12px;
    border-bottom: 1px solid var(--line);
    background: #161b22;
  }
  .sys b { color: var(--muted); font-weight: 600; margin-right: 6px; }
  .sys select {
    background: #241c33;
    color: #e7d9ff;
    border: 1px solid #6d5a9a;
    border-radius: 8px;
    padding: 4px 8px;
  }
  #sys-note { color: var(--muted); }
  .topic.active { background: #243140; }
  .view { display: grid; grid-template-rows: auto 1fr; min-height: 0; }
  .meta { padding: 14px 16px; border-bottom: 1px solid var(--line); }
  .meta-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  .meta h2 { margin: 0; font-size: 18px; }
  #detr-toggle {
    border: 1px solid #6d5a9a;
    background: #241c33;
    color: #e7d9ff;
    border-radius: 999px;
    padding: 8px 14px;
    cursor: pointer;
    font-weight: 650;
  }
  #detr-toggle.on { background: #3b2760; border-color: #c084fc; }
  .perf { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
  .card { border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; background: #141a22; }
  .card b { display: block; margin-bottom: 4px; }
  .card.live { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
  .card span { color: var(--accent); font-variant-numeric: tabular-nums; }
  .body { display: grid; grid-template-columns: minmax(280px, 1.1fr) minmax(260px, 0.9fr); min-height: 0; }
  .stage, .detail { min-height: 0; overflow: auto; }
  .stage {
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0d1116;
    padding: 12px;
  }
  .stage img { display: block; width: 100%; height: auto; background: #000; }
  .frame { position: relative; display: block; width: min(100%, 960px); }
  .zoom {
    position: absolute;
    right: 8px;
    bottom: 8px;
    width: 36px;
    height: 36px;
    border: 0;
    border-radius: 50%;
    background: rgba(8, 12, 16, 0.72);
    color: #fff;
    font-size: 16px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  #player {
    position: fixed;
    inset: 0;
    z-index: 30;
    background: #000;
    display: none;
    align-items: center;
    justify-content: center;
  }
  #player.open { display: flex; }
  #player img { max-width: 100%; max-height: 100%; object-fit: contain; }
  #player .zoom { position: absolute; right: 12px; bottom: 12px; }
  .cam {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 14px;
    margin-top: 12px;
  }
  .cam label { display: block; color: var(--muted); }
  .cam input[type="range"] { width: 100%; }
  .cam .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  .human { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
  .human a { color: #7dd3fc; }
  #human-pop {
    position: fixed;
    inset: 0;
    z-index: 40;
    display: none;
    align-items: center;
    justify-content: center;
    background: rgba(0, 0, 0, 0.55);
  }
  #human-pop.open { display: flex; }
  #human-pop .card { width: min(92vw, 420px); }
  #human-pop a { color: #7dd3fc; word-break: break-all; }
  .boxes { position: absolute; inset: 0; pointer-events: none; }
  .box { position: absolute; border: 2px solid #3dd6c6; box-sizing: border-box; }
  .box span { position: absolute; left: -2px; top: -18px; background: #3dd6c6; color: #04221f; font-size: 12px; padding: 0 4px; white-space: nowrap; }
  .empty { color: var(--muted); padding: 24px; }
  pre {
    margin: 0;
    padding: 14px 16px;
    white-space: pre-wrap;
    word-break: break-word;
    color: #d5deea;
  }
  @media (max-width: 900px) {
    main, .body, .perf, .cam { grid-template-columns: 1fr; }
    aside { max-height: 240px; }
    .frame { width: 100%; }
    .stage { padding: 8px; }
    .meta-row { flex-wrap: wrap; }
  }
</style>
</head>
<body>
<header>
  <h1>WEB RVIZ</h1>
  <span id="status">connecting</span>
</header>
<div class="sys">
  <div><b>CPU</b><span id="sys-cpu">--</span></div>
  <div><b>GPU</b><span id="sys-gpu">--</span></div>
  <div><b>記憶體</b><span id="sys-mem">--</span></div>
  <div><b>溫度</b><span id="sys-temp">--</span></div>
  <div><b>風扇</b><span id="sys-fan">--</span></div>
  <label><b>效能模式</b><select id="sys-mode"></select></label>
  <span id="sys-note"></span>
</div>
<main>
  <aside id="topics"></aside>
  <section class="view">
    <div class="meta">
      <div class="meta-row">
        <h2 id="title">Select a topic</h2>
        <div class="row">
          <button id="detr-on" type="button">開啟 DETR</button>
          <button id="detr-off" type="button">關閉 DETR</button>
        </div>
      </div>
      <div class="perf">
        <div class="card live" id="card-off">
          <b>未開啟 DETR</b>
          <div>Camera <span id="off-hz">--</span> Hz</div>
          <div>FPS <span id="off-fps">--</span></div>
        </div>
        <div class="card" id="card-on">
          <b>已開啟 DETR · CUDA</b>
          <div>Camera <span id="on-hz">--</span> Hz</div>
          <div>DETR <span id="on-fps">--</span> FPS</div>
          <div>推論 <span id="on-ms">--</span> ms</div>
        </div>
      </div>
      <div class="cam">
        <label>亮度 <span id="cam-bright-val">--</span>
          <input id="cam-bright" type="range" min="0" max="255" value="128">
        </label>
        <label>曝光 <span id="cam-exp-val">--</span>
          <input id="cam-exp" type="range" min="1" max="10000" value="156">
        </label>
        <div class="row">
          <label><input id="cam-auto" type="checkbox"> 自動調畫面</label>
          <label><input id="cam-gray" type="checkbox"> 灰階</label>
          <label><input id="cam-edge" type="checkbox" checked> 邊緣加強</label>
        </div>
        <div id="cam-note">OpenCV 依亮度判斷環境</div>
      </div>
      <div class="human">
        <button onclick="ab('backup-a')" type="button">備份 A 版</button>
        <button onclick="ab('sync-b')" type="button">Sync B 版</button>
        <button onclick="ab('restore-a')" type="button">還原 A 版</button>
        <button onclick="ab('restart-ros')" type="button">重啟 ROS</button>
        <button onclick="ab('new-pinggy')" type="button">新 Pinggy</button>
        <span id="ab-note"></span>
      </div>
      <div class="human">
        <button id="human-on" type="button">開啟 humanlike</button>
        <button id="human-off" type="button">關閉 humanlike</button>
        <span id="human-note">humanlike 未開啟</span>
        <a id="human-link" href="#" target="_blank" rel="noopener" hidden>開啟連結</a>
      </div>
    </div>
    <div class="body">
      <div class="stage" id="stage"><div class="empty">Camera images appear here.</div></div>
      <div class="detail"><pre id="detail">Message fields appear here.</pre></div>
    </div>
  </section>
</main>
<div id="player"><img id="player-img" alt="camera fullscreen"><button class="zoom" id="player-close" type="button" aria-label="縮小"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 3v6H3M15 3v6h6M9 21v-6H3M15 21v-6h6"/></svg></button></div>
<div id="human-pop"><div class="card"><b>humanlike 已開啟</b><p><a id="human-pop-link" href="#" target="_blank" rel="noopener"></a></p><button id="human-pop-close" type="button">關閉</button></div></div>
<script>
const topicsEl = document.getElementById("topics");
const statusEl = document.getElementById("status");
const stageEl = document.getElementById("stage");
const detailEl = document.getElementById("detail");
const titleEl = document.getElementById("title");
const cardOff = document.getElementById("card-off");
const cardOn = document.getElementById("card-on");
const player = document.getElementById("player");
const playerImg = document.getElementById("player-img");
let topics = [];
let selected = null;
let img = null;
let boxesEl = null;
let detrOn = false;
let detrHoldUntil = 0;
let boxSig = "";
let cameraHoldUntil = 0;
let cameraAutoGray = false;
let cameraAutoEnhance = false;

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[ch]));
}

function renderTopics() {
  topicsEl.innerHTML = topics.map((topic) => `
    <button class="topic ${topic.kind} ${topic.name === selected ? "active" : ""}" data-name="${escapeHtml(topic.name)}">
      <strong>${escapeHtml(topic.name)}</strong>
      <em>${escapeHtml((topic.types || []).join(", ") || "unknown")}</em><br>
      <small>${topic.publisher_count || 0} publisher${topic.publisher_count === 1 ? "" : "s"} · ${topic.kind}</small>
    </button>`).join("");
  for (const button of topicsEl.querySelectorAll(".topic")) {
    button.onclick = () => selectTopic(button.dataset.name);
  }
}

async function refreshTopics() {
  const response = await fetch("/api/topics");
  const body = await response.json();
  topics = body.topics || [];
  statusEl.textContent = topics.length + " topics";
  renderTopics();
}

function showImage(name) {
  if (!img) {
    stageEl.innerHTML = '<div class="frame" id="frame"><img id="camera" alt="ROS image"><div class="boxes" id="boxes"></div><button class="zoom" id="zoom" type="button" aria-label="放大"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M8 3H3v5M16 3h5v5M8 21H3v-5M16 21h5v-5"/></svg></button></div>';
    img = document.getElementById("camera");
    boxesEl = document.getElementById("boxes");
    document.getElementById("zoom").onclick = openPlayer;
  }
  const next = "/stream.mjpg?name=" + encodeURIComponent(name) + "&t=" + Date.now();
  if (img.dataset.name !== name) {
    img.dataset.name = name;
    img.src = next;
  }
}

function clearImage() {
  img = null;
  boxesEl = null;
  boxSig = "";
  stageEl.innerHTML = '<div class="empty">這個話題不是影像，欄位在右側。</div>';
}

async function openPlayer() {
  if (!img) return;
  playerImg.src = img.src;
  player.classList.add("open");
  try { await player.requestFullscreen(); } catch (err) {}
  try { await screen.orientation.lock("landscape"); } catch (err) {}
}

async function closePlayer() {
  player.classList.remove("open");
  playerImg.removeAttribute("src");
  try { screen.orientation.unlock(); } catch (err) {}
  if (document.fullscreenElement) {
    try { await document.exitFullscreen(); } catch (err) {}
  }
}

document.getElementById("player-close").onclick = closePlayer;
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement) player.classList.remove("open");
});

function showNum(id, value, digits) {
  const el = document.getElementById(id);
  el.textContent = value == null || Number.isNaN(Number(value)) ? "--" : Number(value).toFixed(digits);
}

function drawBoxes(stats) {
  if (!boxesEl) return;
  const detections = detrOn ? (stats.detections || []) : [];
  const sig = JSON.stringify(detections) + ":" + detrOn;
  if (sig === boxSig) return;
  boxSig = sig;
  const width = stats.image_width || 1;
  const height = stats.image_height || 1;
  boxesEl.innerHTML = detections.map((item) => {
    const [x1, y1, x2, y2] = item.box;
    const style = [
      "left:" + (x1 / width * 100) + "%",
      "top:" + (y1 / height * 100) + "%",
      "width:" + ((x2 - x1) / width * 100) + "%",
      "height:" + ((y2 - y1) / height * 100) + "%"
    ].join(";");
    return `<div class="box" style="${style}"><span>${escapeHtml(item.label)} ${Math.round(item.score * 100)}%</span></div>`;
  }).join("");
}

function paintDetr(enabled) {
  detrOn = enabled;
  cardOff.classList.toggle("live", !enabled);
  cardOn.classList.toggle("live", enabled);
  if (!enabled) drawBoxes({detections: []});
}

async function setDetr(enabled) {
  detrHoldUntil = Date.now() + 1500;
  paintDetr(enabled);
  await fetch("/api/detr", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({enabled})
  });
}

document.getElementById("detr-on").onclick = () => setDetr(true);
document.getElementById("detr-off").onclick = () => setDetr(false);

async function selectTopic(name) {
  selected = name;
  renderTopics();
  await refreshDetail();
}

function cameraTopic() {
  const enhanced = document.getElementById("cam-gray").checked || cameraAutoGray || cameraAutoEnhance;
  return enhanced ? "/camera/enhanced" : "/image_raw";
}

async function refreshDetail() {
  if (!selected) return;
  const response = await fetch("/api/topic?name=" + encodeURIComponent(selected));
  const item = await response.json();
  titleEl.textContent = item.name || selected;
  const imageTopic = item.kind === "image" || (item.type || "").endsWith("/Image");
  const keepCamera = selected === "/detr/enable" || selected === "/detr/stats" || selected.startsWith("/camera/");
  const cameraView = selected === "/image_raw" || selected === "/camera/enhanced" || keepCamera;
  if (cameraView) showImage(cameraTopic());
  else if (imageTopic) showImage(selected);
  else if (item.type) clearImage();
  const detail = item.detail || (item.error ? {error: item.error} : {status: "waiting for the first message"});
  detailEl.textContent = JSON.stringify(detail, null, 2);
}

async function refreshDetr() {
  const response = await fetch("/api/detr");
  const stats = await response.json();
  const off = stats.off || {};
  const on = stats.on || {};
  showNum("off-hz", off.camera_hz, 2);
  showNum("off-fps", off.fps, 2);
  showNum("on-hz", on.camera_hz, 2);
  showNum("on-fps", on.fps, 2);
  showNum("on-ms", on.inference_ms, 1);
  if (stats.error) statusEl.textContent = stats.error;
  if (Date.now() > detrHoldUntil && typeof stats.enabled === "boolean") paintDetr(stats.enabled);
  drawBoxes(stats);
}

refreshTopics().then(() => {
  const image = topics.find((topic) => topic.kind === "image" && topic.publisher_count > 0);
  if (image) selectTopic(image.name);
});
setInterval(() => refreshTopics().catch(() => { statusEl.textContent = "topic list unavailable"; }), 2000);
setInterval(() => refreshDetail().catch(() => {}), 700);
setInterval(() => refreshDetr().catch(() => {}), 400);
const modeEl = document.getElementById("sys-mode");
let modeSig = "";
modeEl.onchange = async () => {
  document.getElementById("sys-note").textContent = "切換中";
  await fetch("/api/system", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({mode: Number(modeEl.value)})
  });
};
async function refreshSystem() {
  const response = await fetch("/api/system");
  const stats = await response.json();
  const cpu = stats.cpu || {};
  const gpu = stats.gpu || {};
  const memory = stats.memory || {};
  const temp = stats.temperature || {};
  const fan = stats.fan || {};
  document.getElementById("sys-cpu").textContent =
    (cpu.percent == null ? "--" : cpu.percent.toFixed(1) + "%") + " · " + (cpu.mhz || "--") + " MHz";
  document.getElementById("sys-gpu").textContent =
    (gpu.percent == null ? "--" : gpu.percent.toFixed(1) + "%") + " · " + (gpu.mhz || "--") + " MHz";
  document.getElementById("sys-mem").textContent =
    (memory.used_mb || "--") + " / " + (memory.total_mb || "--") + " MB · " +
    (memory.percent == null ? "--" : memory.percent.toFixed(1) + "%");
  document.getElementById("sys-temp").textContent =
    "CPU " + (temp.cpu_c ?? "--") + "°C · GPU " + (temp.gpu_c ?? "--") + "°C · TJ " + (temp.tj_c ?? "--") + "°C";
  document.getElementById("sys-fan").textContent =
    (fan.rpm ?? "--") + " rpm · PWM " + (fan.pwm_percent ?? "--") + "%";
  const modes = stats.modes || [];
  const sig = JSON.stringify(modes);
  if (sig !== modeSig) {
    modeSig = sig;
    modeEl.innerHTML = modes.map((mode) =>
      `<option value="${mode.id}">${escapeHtml(mode.name)}</option>`).join("");
  }
  if (document.activeElement !== modeEl && stats.mode_id != null) modeEl.value = String(stats.mode_id);
  document.getElementById("sys-note").textContent = stats.applying ? "切換中" : (stats.mode_message || "");
}
setInterval(() => refreshSystem().catch(() => {}), 1000);
refreshSystem().catch(() => {});

const brightEl = document.getElementById("cam-bright");
const expEl = document.getElementById("cam-exp");
const autoEl = document.getElementById("cam-auto");
const grayEl = document.getElementById("cam-gray");
const edgeEl = document.getElementById("cam-edge");

async function postCamera(body) {
  cameraHoldUntil = Date.now() + 1200;
  await fetch("/api/camera", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body)
  });
}

brightEl.onchange = () => postCamera({brightness: Number(brightEl.value), auto: false});
expEl.onchange = () => postCamera({exposure: Number(expEl.value), auto: false});
autoEl.onchange = () => postCamera({auto: autoEl.checked});
grayEl.onchange = () => {
  postCamera({grayscale: grayEl.checked});
  if (img && (img.dataset.name === "/image_raw" || img.dataset.name === "/camera/enhanced")) showImage(cameraTopic());
};
edgeEl.onchange = () => postCamera({edge: edgeEl.checked});

async function refreshCamera() {
  const response = await fetch("/api/camera");
  const stats = await response.json();
  if (Date.now() > cameraHoldUntil) {
    if (stats.brightness != null && document.activeElement !== brightEl) {
      brightEl.value = stats.brightness;
      document.getElementById("cam-bright-val").textContent = stats.brightness;
    }
    if (stats.exposure != null && document.activeElement !== expEl) {
      expEl.value = stats.exposure;
      document.getElementById("cam-exp-val").textContent = stats.exposure;
    }
    if (typeof stats.auto === "boolean") autoEl.checked = stats.auto;
    if (typeof stats.grayscale === "boolean") grayEl.checked = stats.grayscale;
    if (typeof stats.edge === "boolean") edgeEl.checked = stats.edge;
  }
  const scene = stats.scene || "unknown";
  const luma = stats.mean_luma == null ? "--" : stats.mean_luma;
  document.getElementById("cam-note").textContent =
    "環境 " + scene + " · 亮度 " + luma + (stats.highlight == null ? "" : " · 最亮 " + stats.highlight) + (stats.edge ? " · 邊緣加強" : "") + (stats.auto_gray ? " · 自動灰階" : "") + (stats.error ? " · " + stats.error : "");
  cameraAutoGray = Boolean(stats.auto_gray);
  cameraAutoEnhance = Boolean(stats.auto_enhance);
  if (img && (img.dataset.name === "/image_raw" || img.dataset.name === "/camera/enhanced")) {
    const want = cameraTopic();
    if (img.dataset.name !== want) showImage(want);
  }
}
setInterval(() => refreshCamera().catch(() => {}), 800);
refreshCamera().catch(() => {});

const humanNote = document.getElementById("human-note");
const humanLink = document.getElementById("human-link");
const humanPop = document.getElementById("human-pop");
const humanPopLink = document.getElementById("human-pop-link");

function paintHuman(stats, popup) {
  const on = Boolean(stats.enabled);
  humanNote.textContent = stats.error ? stats.error : (on ? "humanlike 已開啟" : "humanlike 未開啟");
  if (stats.url) {
    humanLink.hidden = false;
    humanLink.href = stats.url;
    humanLink.textContent = stats.url;
    humanPopLink.href = stats.url;
    humanPopLink.textContent = stats.url;
    if (popup) humanPop.classList.add("open");
  } else {
    humanLink.hidden = true;
  }
}

async function setHumanlike(enabled) {
  humanNote.textContent = enabled ? "開啟中" : "關閉中";
  const response = await fetch("/api/humanlike", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({enabled})
  });
  const stats = await response.json();
  paintHuman(stats, enabled && Boolean(stats.url));
}

document.getElementById("human-on").onclick = () => setHumanlike(true);
document.getElementById("human-off").onclick = () => setHumanlike(false);
document.getElementById("human-pop-close").onclick = () => humanPop.classList.remove("open");

async function refreshHumanlike() {
  const response = await fetch("/api/humanlike");
  paintHuman(await response.json(), false);
}
setInterval(() => refreshHumanlike().catch(() => {}), 3000);
refreshHumanlike().catch(() => {});
async function ab(action){document.getElementById("ab-note").textContent=action+" 執行中…";
 const r=await fetch("/api/ab",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action})});
 const s=await r.json();document.getElementById("ab-note").textContent=(s.output||s.error||"").slice(-300);}
</script>
</body>
</html>
"""


def spin_loop():
    next_graph = 0.0
    while rclpy.ok():
        now = time.time()
        if now >= next_graph:
            try:
                NODE.refresh_graph()
            except Exception as exc:
                NODE.get_logger().error(f"graph refresh failed: {exc}")
            next_graph = now + 1.0
        for topic in ("/image_raw", "/detr/stats", "/system/stats", "/camera/tune"):
            if topic not in NODE.watched:
                NODE.commands.put(("watch", topic))
        NODE.pump()
        rclpy.spin_once(NODE, timeout_sec=0.05)


def main():
    global NODE
    rclpy.init()
    NODE = WebRviz(CACHE)
    threading.Thread(target=spin_loop, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    NODE.get_logger().info(f"web rviz at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        NODE.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
