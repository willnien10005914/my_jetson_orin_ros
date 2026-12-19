#!/usr/bin/env python3
"""Web RViz: browse ROS 2 topics and open a message or camera image."""

import json
import os
import queue
import re
import sqlite3
import subprocess
import uuid
import numpy as np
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
        self.yolo_pub = self.create_publisher(Bool, "/yolo/enable", ENABLE_QOS)
        self.depth_pub = self.create_publisher(Bool, "/depth/enable", ENABLE_QOS)
        self.colorize_pub = self.create_publisher(Bool, "/colorize/enable", ENABLE_QOS)
        self.depth_click_pub = self.create_publisher(String, "/depth/click", 10)
        self.mode_pub = self.create_publisher(String, "/system/mode", 10)
        self.camera_pub = self.create_publisher(String, "/camera/cmd", 10)
        self.detr_enabled = False
        self.yolo_enabled = False
        self.depth_enabled = False
        self.colorize_enabled = False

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
            elif name.startswith("/detr") or name.startswith("/yolo"):
                kind = "detr"
            elif name.startswith("/depth"):
                kind = "camera"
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
        qos = ENABLE_QOS if name in ("/detr/enable", "/yolo/enable", "/depth/enable", "/colorize/enable") else IMAGE_QOS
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
        if isinstance(msg, String) and (name in ("/detr/stats", "/yolo/stats", "/depth/stats", "/colorize/stats", "/system/stats", "/camera/tune") or name.startswith("/yolo/")):
            try:
                payload["detail"] = json.loads(msg.data)
            except json.JSONDecodeError as exc:
                payload["detail"] = {"error": str(exc), "data": msg.data}
            if name.startswith("/detr") or name.startswith("/yolo"):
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
                if VLM["enabled"]:
                    vlm_judge(frame)  # low-freq, cached params
                if LOWLIGHT["enabled"] or VLM["enabled"]:
                    ok0, enc0 = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                    if ok0: payload["jpeg_original"] = enc0.tobytes()
                    frame = lowlight_enhance(frame, count)
                payload["vlm"] = vlm_state()
                payload["quality"] = quality_score(frame)
                payload["lowlight"] = lowlight_state()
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
                if enabled:
                    self.yolo_enabled = False
                    other = Bool()
                    other.data = False
                    self.yolo_pub.publish(other)
                continue
            if isinstance(command, tuple) and command[0] == "yolo":
                enabled = bool(command[1])
                message = Bool()
                message.data = enabled
                self.yolo_enabled = enabled
                self.yolo_pub.publish(message)
                if enabled:
                    self.detr_enabled = False
                    other = Bool()
                    other.data = False
                    self.enable_pub.publish(other)
                continue
            if isinstance(command, tuple) and command[0] == "depth":
                enabled = bool(command[1])
                message = Bool()
                message.data = enabled
                self.depth_enabled = enabled
                self.depth_pub.publish(message)
                continue
            if isinstance(command, tuple) and command[0] == "colorize":
                enabled = bool(command[1])
                message = Bool()
                message.data = enabled
                self.colorize_enabled = enabled
                self.colorize_pub.publish(message)
                continue
            if isinstance(command, tuple) and command[0] == "depth_click":
                message = String()
                message.data = json.dumps(command[1])
                self.depth_click_pub.publish(message)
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


# B2 low-light enhancement: display-stream only (never feeds YOLO/DETR),
# default OFF so B FPS baseline stays clean. Full CLAHE every 3rd frame,
# cheap cached gamma LUT on skipped frames; toggle via /api/lowlight.
LOWLIGHT = {"enabled": False, "gamma": 1.0, "lut": None, "frames": 0, "full": 0, "ms": 0.0}
_CLAHE = None
def lowlight_enhance(frame, seq):
    global _CLAHE
    t0 = time.time(); LOWLIGHT["frames"] += 1
    if seq % 3 == 0 or LOWLIGHT["lut"] is None:
        small = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
        luma = max(8.0, float(small.mean()))
        gamma = max(0.45, min(1.0, (luma / (VLM["params"]["gamma_target"] if VLM["enabled"] else 130.0)) ** 0.9))  # darker -> stronger lift
        LOWLIGHT["gamma"] = round(gamma, 3)
        LOWLIGHT["lut"] = np.array([min(255, int(255 * (i / 255.0) ** gamma)) for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(frame, LOWLIGHT["lut"])
        if _CLAHE is None:
            _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.convertScaleAbs(hsv[:, :, 1], alpha=VLM["params"]["saturation"] if VLM["enabled"] else 1.35)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if VLM["enabled"] and VLM["params"]["warmth"]:
            w = VLM["params"]["warmth"]
            out[:, :, 2] = cv2.convertScaleAbs(out[:, :, 2], alpha=1 + w)
            out[:, :, 0] = cv2.convertScaleAbs(out[:, :, 0], alpha=1 - w)
        LOWLIGHT["full"] += 1
    else:
        out = cv2.LUT(frame, LOWLIGHT["lut"])  # skipped frame: LUT only
    LOWLIGHT["ms"] = round((time.time() - t0) * 1000, 2)
    return out

def lowlight_state():
    return {k: v for k, v in LOWLIGHT.items() if k != "lut"}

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

# VLM judge + colorize: low-frequency (every 5s, 320px thumb) scene/brightness/
# color suggestion driving B2 colorize params. Display-stream only, never feeds
# YOLO/DETR, default OFF, AB-restorable. Lightweight judge now; a real VLM can
# be plugged via JETSON_VLM_CMD (reads JPEG path, prints JSON) -- model download
# needs Will approval. Suggested: Qwen2-VL-2B / SmolVLM-256M INT4 on Orin.
import os, subprocess, tempfile
VLM = {"enabled": False, "last": 0.0, "judgments": 0, "scene": "-", "verdict": "-",
       "params": {"gamma_target": 110.0, "saturation": 1.35, "warmth": 0.0}, "ms": 0.0, "source": "lightweight"}
def vlm_judge(frame):
    now = time.time()
    if now - VLM["last"] < 5.0:
        return
    VLM["last"] = now; t0 = now
    q = quality_score(frame)
    small = cv2.resize(frame, (320, 240))
    b, g, r = [float(small[:, :, i].mean()) for i in range(3)]
    luma = q["luma"]
    scene = "低光室內" if luma < 60 else "室內" if luma < 160 else "明亮/室外"
    # color suggestion: lift dark, boost saturation when washed out, warm if blue-cast
    VLM["params"] = {"gamma_target": 150.0 if luma < 60 else 130.0,
                     "saturation": round(2.0 if abs(r-b) < 8 else 1.35, 2),
                     "warmth": round(max(-0.15, min(0.15, (b - r) / 200.0)), 3)}
    VLM["scene"] = scene; VLM["verdict"] = q["verdict"]; VLM["quality"] = q
    cmd = os.environ.get("JETSON_VLM_CMD")
    if cmd:
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                cv2.imwrite(f.name, small); path = f.name
            out = subprocess.run(cmd.split() + [path], capture_output=True, text=True, timeout=20)
            d = json.loads(out.stdout.strip().splitlines()[-1])
            VLM["scene"] = str(d.get("scene", scene)); VLM["verdict"] = str(d.get("verdict", q["verdict"]))
            for k in VLM["params"]:
                if k in d: VLM["params"][k] = float(d[k])
            VLM["source"] = "external-vlm"
        except Exception as exc:
            VLM["source"] = f"lightweight (vlm cmd failed: {exc})"
    VLM["judgments"] += 1; VLM["ms"] = round((time.time()-t0)*1000, 1)
def vlm_state():
    return {k: v for k, v in VLM.items() if k != "last"}


# Agent chat (Muse <-> Cursor, Will approves): messages in Jetson folder
# <repo>/agent_chat/agent_chat.sqlite + messages.jsonl mirror. A Muse message
# is only a proposal until Will approves it in web UI; approval assigns a
# task_id (TASK-YYYYMMDD-XXXXXX). Cursor must only execute approved task_ids,
# claim/done with that id, and may reply as author=cursor. Will then asks Muse
# in Muse UI to act on that task_id. No approval = no execution.
AGENT_DIR = Path(os.environ.get("JETSON_AGENT_DIR", Path(__file__).resolve().parent.parent / "agent_chat"))
def _agent_db():
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(AGENT_DIR / "agent_chat.sqlite"); db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS messages(
      id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, author TEXT, text TEXT,
      status TEXT DEFAULT 'pending', task_id TEXT, reply_to INTEGER)""")
    return db
def agent_list(limit=100):
    db=_agent_db(); rows=db.execute("SELECT * FROM messages ORDER BY id DESC LIMIT ?",(limit,)).fetchall(); db.close()
    # approve_pin_required only says a PIN is configured (JETSON_AGENT_APPROVE_PIN
    # on the Jetson service); the PIN itself is never returned. Set it before
    # exposing the page through a public Pinggy link, else anyone with the
    # link could press approve.
    return {"ok":True,"dir":str(AGENT_DIR),"approve_pin_required":bool(os.environ.get("JETSON_AGENT_APPROVE_PIN")),"messages":[dict(r) for r in reversed(rows)]}
def agent_post(body):
    action=str(body.get("action","post")); db=_agent_db()
    try:
        if action=="post":
            author=str(body.get("author","muse")).lower()
            if author not in ("muse","cursor","will"): return {"ok":False,"error":"author must be muse/cursor/will"}
            text=str(body.get("text","")).strip()[:4000]
            if not text: return {"ok":False,"error":"empty text"}
            cur=db.execute("INSERT INTO messages(ts,author,text,status,reply_to) VALUES(?,?,?,?,?)",
                (time.time(),author,text,"pending",body.get("reply_to")))
            db.commit(); mid=cur.lastrowid
            with open(AGENT_DIR/"messages.jsonl","a") as f: f.write(json.dumps({"id":mid,"author":author,"text":text,"status":"pending","ts":time.time()},ensure_ascii=False)+"\n")
            return {"ok":True,"id":mid,"status":"pending","note":"waiting Will approval in web UI"}
        mid=int(body.get("id",0))
        row=db.execute("SELECT * FROM messages WHERE id=?",(mid,)).fetchone()
        if not row: return {"ok":False,"error":"no such message"}
        if action in ("approve","reject"):  # Will only (web UI button)
            pin=os.environ.get("JETSON_AGENT_APPROVE_PIN","")
            if pin and str(body.get("pin",""))!=pin:
                return {"ok":False,"error":"approve PIN required/wrong"}
            if action=="approve":
                if row["status"] in ("approved","claimed","done") and row["task_id"]:
                    return {"ok":True,"id":mid,"task_id":row["task_id"],"status":row["status"]}
                if row["status"]!="pending":
                    return {"ok":False,"error":f"cannot approve status={row['status']}"}
                task_id="TASK-"+time.strftime("%Y%m%d")+"-"+uuid.uuid4().hex[:6].upper()
                db.execute("UPDATE messages SET status='approved',task_id=? WHERE id=? AND status='pending'",(task_id,mid)); db.commit()
                return {"ok":True,"id":mid,"task_id":task_id,"status":"approved"}
            if row["status"]!="pending":
                return {"ok":False,"error":f"cannot reject status={row['status']}"}
            db.execute("UPDATE messages SET status='rejected' WHERE id=? AND status='pending'",(mid,)); db.commit()
            return {"ok":True,"id":mid,"status":"rejected"}
        if action in ("claim","done"):
            if not row["task_id"] or str(body.get("task_id",""))!=row["task_id"]:
                return {"ok":False,"error":"task_id mismatch: only Will-approved task_id may execute"}
            want="approved" if action=="claim" else "claimed"
            if row["status"]!=want:
                return {"ok":False,"error":f"cannot {action} status={row['status']} (need {want})"}
            st="claimed" if action=="claim" else "done"
            db.execute("UPDATE messages SET status=? WHERE id=? AND status=?",(st,mid,want)); db.commit()
            return {"ok":True,"id":mid,"task_id":row["task_id"],"status":st}
        return {"ok":False,"error":"unknown action"}
    finally: db.close()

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
        if parsed.path == "/api/yolo":
            self._json(200, yolo_state())
            return
        if parsed.path == "/api/depth":
            self._json(200, depth_state())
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
        if parsed.path == "/api/lowlight":
            self._json(200, lowlight_state())
            return
        if parsed.path == "/api/vlm":
            self._json(200, vlm_state())
            return
        if parsed.path == "/api/colorize":
            self._json(200, colorize_state())
            return
        if parsed.path == "/api/agent":
            self._json(200, agent_list())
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
            orig = parse_qs(parsed.query).get("original", [""])[0] == "1"
            jpeg = wait_jpeg(name, 3.0, "jpeg_original" if orig else "jpeg")
            if jpeg is None and orig:
                # VLM/lowlight off: no separate original is stored; the
                # unenhanced frame is the current jpeg, so serve it
                # instead of a broken "before" image.
                jpeg = wait_jpeg(name, 1.0, "jpeg")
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
        if parsed.path not in ("/api/detr", "/api/yolo", "/api/detect", "/api/depth", "/api/system", "/api/camera", "/api/humanlike", "/api/ab", "/api/lowlight", "/api/vlm", "/api/colorize", "/api/agent"):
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
        if parsed.path == "/api/yolo":
            NODE.commands.put(("yolo", bool(body.get("enabled"))))
            time.sleep(0.15)
            self._json(200, yolo_state())
            return
        if parsed.path == "/api/detect":
            model = str(body.get("model") or "off")
            if model not in ("detr", "yolo", "off"):
                self._json(400, {"error": "model must be detr, yolo, or off"})
                return
            NODE.commands.put(("detr", model == "detr"))
            NODE.commands.put(("yolo", model == "yolo"))
            time.sleep(0.2)
            self._json(200, {"model": model, "detr": detr_state(), "yolo": yolo_state()})
            return
        if parsed.path == "/api/depth":
            if "enabled" in body:
                NODE.commands.put(("depth", bool(body.get("enabled"))))
            if "click" in body and isinstance(body.get("click"), dict):
                NODE.commands.put(("depth_click", body["click"]))
            time.sleep(2.0 if "click" in body else 0.2)
            self._json(200, depth_state())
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
        if parsed.path == "/api/lowlight":
            LOWLIGHT["enabled"] = bool(body.get("enabled"))
            LOWLIGHT["lut"] = None
            self._json(200, lowlight_state())
            return
        if parsed.path == "/api/agent":
            self._json(200, agent_post(body))
            return
        if parsed.path == "/api/vlm":
            VLM["enabled"] = bool(body.get("enabled")); VLM["last"] = 0.0
            self._json(200, vlm_state())
            return
        if parsed.path == "/api/colorize":
            NODE.commands.put(("colorize", bool(body.get("enabled"))))
            time.sleep(0.2)
            self._json(200, colorize_state())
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
        last_count = -1
        try:
            while True:
                item = CACHE.get(name) or {}
                jpeg = item.get("jpeg")
                count = int(item.get("count", 0))
                # B: never resend the same frame; wait for a new seq instead
                # of polling out duplicates that waste Wi-Fi/Pinggy bandwidth.
                if not jpeg or count == last_count:
                    time.sleep(0.01)
                    continue
                last_count = count
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode() + b"\r\n\r\n"
                )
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
    published = {key: value for key, value in item.items() if key not in ("jpeg","jpeg_original")}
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


def yolo_state():
    item = CACHE.get("/yolo/stats") or {}
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    detail = dict(detail)
    if NODE is not None:
        detail["requested"] = NODE.yolo_enabled
    detail.setdefault("enabled", False)
    return detail


def depth_state():
    item = CACHE.get("/depth/stats") or {}
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    detail = dict(detail)
    if NODE is not None:
        detail["requested"] = NODE.depth_enabled
    detail.setdefault("enabled", False)
    return detail


def colorize_state():
    item = CACHE.get("/colorize/stats") or {}
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    detail = dict(detail)
    if NODE is not None:
        detail["requested"] = NODE.colorize_enabled
    detail.setdefault("enabled", False)
    detail.setdefault("model_ready", False)
    detail.setdefault("source", "off")
    detail.setdefault("topic", "/camera/colorized")
    return detail


def detr_state():
    item = CACHE.get("/detr/stats") or {}
    # honest metrics: camera_hz=new frames received, stream_fps=web resend rate
    cam = CACHE.get("/image_raw") or {}
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    detail = dict(detail)
    detail.setdefault("metrics", {})
    detail["metrics"].update({"camera_hz_received": cam.get("hz"), "new_frame_count": cam.get("count"),
      "stream_interval_s": STREAM_INTERVAL, "stream_max_resend_fps": round(1/STREAM_INTERVAL,1),
      "note": "stream fps is resend cap, not camera/model fps"})
    item = dict(item); item["detail"] = detail
    detail = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    detail = dict(detail)
    if NODE is not None:
        detail["requested"] = NODE.detr_enabled
    detail.setdefault("enabled", False)
    return detail


def wait_jpeg(name, timeout, key="jpeg"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        item = CACHE.get(name) or {}
        jpeg = item.get(key)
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
          <button id="yolo-on" type="button">開啟 YOLO</button>
          <button id="yolo-off" type="button">關閉 YOLO</button>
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
        <div class="card" id="card-yolo">
          <b>YOLO11n · CUDA</b>
          <div>Camera <span id="yolo-hz">--</span> Hz</div>
          <div>YOLO <span id="yolo-fps">--</span> FPS</div>
          <div>推論 <span id="yolo-ms">--</span> ms</div>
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
        <button id="depth-on" type="button">開啟深度</button>
        <button id="depth-off" type="button">關閉深度</button>
        <label><input id="depth-layer" type="checkbox"> 深度圖層</label>
        <span id="depth-note">在影像上點一下，可看該處相對深度</span>
      </div>
      <div class="human">
        <button onclick="ab('backup-a')" type="button">備份 A 版</button>
        <button onclick="ab('sync-b')" type="button">Sync B 版</button>
        <button onclick="ab('restore-a')" type="button">還原 A 版</button>
        <button onclick="ab('restart-ros')" type="button">重啟 ROS</button>
        <button onclick="ab('new-pinggy')" type="button">新 Pinggy</button>
        <span id="ab-note"></span>
        <label><input id="lowlight" type="checkbox"> B2 低光 AI 增強（預設關，跳幀）</label><span id="lowlight-note"></span> <label><input id="vlm" type="checkbox"> VLM 判斷畫面並上色（預設關，5秒抽幀）</label><span id="vlm-note"></span><div id="vlm-panel" style="margin:6px 0;padding:8px;border:1px solid #888;border-radius:8px">VLM 分析：等待開啟…</div><div id="vlm-compare" style="display:flex;gap:8px"><figure style="flex:1;margin:0">上色前<img id="vlm-before" style="width:100%"></figure><figure style="flex:1;margin:0">VLM上色後<img id="vlm-after" style="width:100%"></figure></div><div style="margin-top:6px"><label><input id="colorize" type="checkbox"> AI 上色預測 node（預設關，跳幀，/camera/colorized）</label><span id="colorize-note"></span><div id="colorize-panel" style="margin:6px 0;padding:8px;border:1px solid #888;border-radius:8px">AI 上色：等待開啟…（顏色為模型預測）</div><div style="display:flex;gap:8px"><figure style="flex:1;margin:0">原圖<img id="colorize-before" style="width:100%"></figure><figure style="flex:1;margin:0">AI 預測上色<img id="colorize-after" style="width:100%"></figure></div></div>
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
<section id="agent-chat" style="border-top:1px solid var(--line);padding:14px 18px;background:#151a21">
 <h2 style="margin:0 0 6px">Agent 對話（Muse ↔ Cursor，Will 核準才執行）</h2>
 <div style="color:var(--muted)">Muse 留言只是提案；Will 按「核準」產生 assign task ID，Cursor 只執行核準的 task ID 並留言回覆；Will 再於 Muse UI 依 task ID 請 Muse 修改。對話存 Jetson folder agent_chat/（sqlite + jsonl）。</div>
 <div id="agent-msgs" style="margin:10px 0;display:grid;gap:8px"></div>
 <div style="display:flex;gap:8px;flex-wrap:wrap">
  <select id="agent-author"><option value="muse">Muse</option><option value="cursor">Cursor</option><option value="will">Will</option></select>
  <input id="agent-text" placeholder="留言給對方 agent…" style="flex:1;min-width:200px;padding:8px">
  <button id="agent-send" type="button">留言（待核準）</button>
 </div>
</section>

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
const cardYolo = document.getElementById("card-yolo");
const player = document.getElementById("player");
const playerImg = document.getElementById("player-img");
let topics = [];
let selected = null;
let img = null;
let boxesEl = null;
let detrOn = false;
let yoloOn = false;
let depthLayer = false;
let activeDetections = [];
let imageWidth = 1280;
let imageHeight = 960;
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
    img.onclick = onImageClick;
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
  const detections = (detrOn || yoloOn) ? (stats.detections || []) : [];
  activeDetections = detections;
  if (stats.image_width) imageWidth = stats.image_width;
  if (stats.image_height) imageHeight = stats.image_height;
  const sig = JSON.stringify(detections) + ":" + detrOn + ":" + yoloOn;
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
  paintDetector(enabled ? "detr" : (yoloOn ? "yolo" : "off"));
}

function paintDetector(model) {
  detrOn = model === "detr";
  yoloOn = model === "yolo";
  cardOff.classList.toggle("live", !detrOn && !yoloOn);
  cardOn.classList.toggle("live", detrOn);
  cardYolo.classList.toggle("live", yoloOn);
  if (!detrOn && !yoloOn) drawBoxes({detections: []});
}

async function setDetector(model) {
  detrHoldUntil = Date.now() + 1500;
  paintDetector(model);
  await fetch("/api/detect", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({model})
  });
}

async function setDetr(enabled) {
  await setDetector(enabled ? "detr" : (yoloOn ? "yolo" : "off"));
}

async function setYolo(enabled) {
  await setDetector(enabled ? "yolo" : (detrOn ? "detr" : "off"));
}

document.getElementById("detr-on").onclick = () => setDetector("detr");
document.getElementById("detr-off").onclick = async () => {
  detrHoldUntil = Date.now() + 1500;
  if (!yoloOn) paintDetector("off");
  await fetch("/api/detr", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({enabled: false})
  });
};
document.getElementById("yolo-on").onclick = () => setDetector("yolo");
document.getElementById("yolo-off").onclick = async () => {
  detrHoldUntil = Date.now() + 1500;
  if (!detrOn) paintDetector("off");
  await fetch("/api/yolo", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({enabled: false})
  });
};

function hitDetection(x, y) {
  return activeDetections.find((item) => {
    const [x1, y1, x2, y2] = item.box;
    return x >= x1 && x <= x2 && y >= y1 && y <= y2;
  }) || null;
}

async function onImageClick(event) {
  if (!img) return;
  const rect = img.getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width * imageWidth;
  const y = (event.clientY - rect.top) / rect.height * imageHeight;
  const hit = hitDetection(x, y);
  document.getElementById("depth-note").textContent = "深度計算中";
  const response = await fetch("/api/depth", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({click: {x, y, box: hit ? hit.box : null, label: hit ? hit.label : ""}})
  });
  const stats = await response.json();
  paintDepth(stats);
}

function paintDepth(stats) {
  const click = stats.click;
  const note = document.getElementById("depth-note");
  if (stats.error) {
    note.textContent = stats.error;
    return;
  }
  if (!click) {
    note.textContent = stats.model_ready ? "在影像上點一下，可看該處相對深度" : "深度模型載入中";
    return;
  }
  const name = click.label ? click.label + " · " : "";
  const objectText = click.object_relative == null ? "" : " · 物件 " + click.object_relative;
  note.textContent = name + "相對深度 " + click.relative + objectText + " · 比畫面 " + click.nearer_percent + "% 更近 · 非公尺";
}

async function setDepth(enabled) {
  depthLayer = enabled;
  document.getElementById("depth-layer").checked = enabled;
  await fetch("/api/depth", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({enabled})
  });
  if (img) showImage(cameraTopic());
}

document.getElementById("depth-on").onclick = () => setDepth(true);
document.getElementById("depth-off").onclick = () => setDepth(false);
document.getElementById("depth-layer").onchange = () => setDepth(document.getElementById("depth-layer").checked);

async function selectTopic(name) {
  selected = name;
  renderTopics();
  await refreshDetail();
}

function cameraTopic() {
  if (depthLayer) return "/depth/image";
  const enhanced = document.getElementById("cam-gray").checked || cameraAutoGray || cameraAutoEnhance;
  return enhanced ? "/camera/enhanced" : "/image_raw";
}

async function refreshDetail() {
  if (!selected) return;
  const response = await fetch("/api/topic?name=" + encodeURIComponent(selected));
  const item = await response.json();
  titleEl.textContent = item.name || selected;
  const imageTopic = item.kind === "image" || (item.type || "").endsWith("/Image");
  const keepCamera = selected.startsWith("/detr/") || selected.startsWith("/camera/") || selected.startsWith("/yolo/") || selected.startsWith("/depth"); // stats topics keep camera image visible
  const cameraView = selected === "/image_raw" || selected === "/camera/enhanced" || selected === "/depth/image" || keepCamera;
  if (cameraView) showImage(cameraTopic());
  else if (imageTopic) showImage(selected);
  else if (item.type) clearImage();
  const detail = item.detail || (item.error ? {error: item.error} : {status: "waiting for the first message"});
  detailEl.textContent = JSON.stringify(detail, null, 2);
}

async function refreshDetr() {
  const response = await fetch("/api/detr");
  const yoloResponse = await fetch("/api/yolo");
  const stats = await response.json();
  const yolo = await yoloResponse.json();
  const off = stats.off || {};
  const on = stats.on || {};
  const yoloOnStats = yolo.on || {};
  showNum("off-hz", off.camera_hz, 2);
  showNum("off-fps", off.fps, 2);
  showNum("on-hz", on.camera_hz, 2);
  showNum("on-fps", on.fps, 2);
  showNum("on-ms", on.inference_ms, 1);
  showNum("yolo-hz", yoloOnStats.camera_hz || (yolo.off || {}).camera_hz, 2);
  showNum("yolo-fps", yoloOnStats.fps, 2);
  showNum("yolo-ms", yoloOnStats.inference_ms, 1);
  if (stats.error) statusEl.textContent = stats.error;
  if (yolo.error) statusEl.textContent = yolo.error;
  if (Date.now() > detrHoldUntil) {
    if (yolo.enabled) paintDetector("yolo");
    else if (stats.enabled) paintDetector("detr");
    else paintDetector("off");
  }
  drawBoxes(yolo.enabled ? yolo : stats);
}

async function refreshDepth() {
  const response = await fetch("/api/depth");
  const stats = await response.json();
  if (typeof stats.enabled === "boolean" && document.activeElement !== document.getElementById("depth-layer")) {
    depthLayer = stats.enabled;
    document.getElementById("depth-layer").checked = stats.enabled;
  }
  if (stats.click) paintDepth(stats);
}

refreshTopics().then(() => {
  const image = topics.find((topic) => topic.kind === "image" && topic.publisher_count > 0);
  if (image) selectTopic(image.name);
});
setInterval(() => refreshTopics().catch(() => { statusEl.textContent = "topic list unavailable"; }), 2000);
setInterval(() => refreshDetail().catch(() => {}), 700);
setInterval(() => refreshDetr().catch(() => {}), 400);
setInterval(() => refreshDepth().catch(() => {}), 800);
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
  cameraHoldUntil = Date.now() + 6000;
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
  if (img && (img.dataset.name === "/image_raw" || img.dataset.name === "/camera/enhanced" || img.dataset.name === "/depth/image")) {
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
let vlmHoldUntil=0,vlmUserChecked=null;
document.getElementById("vlm").addEventListener("change", async (e)=>{
 vlmUserChecked=e.target.checked;vlmHoldUntil=Date.now()+8000;
 const r=await fetch("/api/vlm",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enabled:vlmUserChecked})});
 const d=await r.json();document.getElementById("vlm-note").textContent=d.enabled?"VLM 上色開（顏色推測）":"VLM 關";});
async function vlmPoll(){try{const d=await(await fetch("/api/vlm")).json();
 if(Date.now()>vlmHoldUntil&&document.activeElement!==document.getElementById("vlm"))document.getElementById("vlm").checked=!!d.enabled;
 document.getElementById("vlm-panel").textContent=d.enabled?`VLM 分析結果｜場景：${d.scene}｜判斷：${d.verdict}｜品質分：${d.quality?.score??"-"}（亮度 ${d.quality?.luma??"-"} 對比 ${d.quality?.contrast??"-"}）｜judgments：${d.judgments}｜來源：${d.source}｜上色參數 gamma目標 ${d.params.gamma_target} 飽和 ${d.params.saturation} 暖色 ${d.params.warmth}｜${d.ms}ms`:"VLM 未開啟，勾選後每5秒分析並上色（顏色為推測）";
}catch(e){document.getElementById("vlm-panel").textContent="VLM 讀取失敗："+e;}}
vlmPoll();setInterval(vlmPoll,2000);
let colorizeHoldUntil=0,colorizeUserChecked=null;
document.getElementById("colorize").addEventListener("change", async (e)=>{
 colorizeUserChecked=e.target.checked;colorizeHoldUntil=Date.now()+8000;
 const r=await fetch("/api/colorize",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enabled:colorizeUserChecked})});
 const d=await r.json();document.getElementById("colorize-note").textContent=colorizeUserChecked?"AI 上色開（顏色預測）":"AI 上色關";});
async function colorizePoll(){try{const d=await(await fetch("/api/colorize")).json();
 if(Date.now()>colorizeHoldUntil&&document.activeElement!==document.getElementById("colorize"))document.getElementById("colorize").checked=!!(d.enabled||d.requested);
 document.getElementById("colorize-panel").textContent=(d.enabled||d.requested)?`AI 上色｜來源：${d.source}｜模型就緒：${d.model_ready?"是":"否（fallback/載入中）"}｜推論：${d.inference_ms??"-"}ms 每${d.every_n_frames??3}幀｜已發布：${d.published??0}｜飽和 ${d.saturation_before??"-"}→${d.saturation_after??"-"}｜camera ${d.camera_hz??"-"}Hz${d.error?"｜"+d.error:""}`:"AI 上色未開啟，勾選後 colorize node 以模型預測顏色發布 /camera/colorized（顏色為推測，不餵 YOLO/DETR）";
}catch(e){document.getElementById("colorize-panel").textContent="AI 上色讀取失敗："+e;}}
colorizePoll();setInterval(colorizePoll,2000);
setInterval(()=>{const t=Date.now();document.getElementById("colorize-before").src="/snapshot.jpg?name=/image_raw&original=1&t="+t;document.getElementById("colorize-after").src="/snapshot.jpg?name=/camera/colorized&t="+t;},3000);
setInterval(()=>{const t=Date.now();document.getElementById("vlm-before").src="/snapshot.jpg?name=/image_raw&original=1&t="+t;document.getElementById("vlm-after").src="/snapshot.jpg?name=/image_raw&t="+t;},3000);
document.getElementById("lowlight").addEventListener("change", async (e)=>{
 const r=await fetch("/api/lowlight",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enabled:e.target.checked})});
 const d=await r.json();document.getElementById("lowlight-note").textContent=d.enabled?"低光增強開（顏色為推測）":"低光增強關";});

async function agentRefresh(){const r=await fetch("/api/agent");const d=await r.json();window._agentPin=!!d.approve_pin_required; if(!d.approve_pin_required) console.warn("PIN 未設定: JETSON_AGENT_APPROVE_PIN，公開連結任何人可核準");
 document.getElementById("agent-msgs").innerHTML=(d.messages||[]).map(m=>
  `<div class="card"><b>#${m.id} ${escapeHtml(m.author)}</b> <span>${escapeHtml(m.status)}${m.task_id?" · "+escapeHtml(m.task_id):""}</span><div>${escapeHtml(m.text)}</div>`+
  (m.status==="pending"?`<button onclick="agentAct('approve',${m.id})">核準（產生 task ID）</button> <button onclick="agentAct('reject',${m.id})">拒絕</button>`:"")+
  `</div>`).join("")||"<div class='empty'>尚無留言</div>";}
async function agentAct(action,id){let pin=sessionStorage.getItem("agentPin")||"";
 if(window._agentPin&&!pin){pin=prompt("核準 PIN（Jetson 服務 JETSON_AGENT_APPROVE_PIN）")||"";sessionStorage.setItem("agentPin",pin);}
 const r=await fetch("/api/agent",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action,id,pin})});
 const d=await r.json();if(!d.ok){sessionStorage.removeItem("agentPin");alert(d.error||"失敗");}agentRefresh();}
document.getElementById("agent-send").onclick=async()=>{const t=document.getElementById("agent-text");
 await fetch("/api/agent",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action:"post",author:document.getElementById("agent-author").value,text:t.value})});
 t.value="";agentRefresh();};
setInterval(()=>agentRefresh().catch(()=>{}),3000);agentRefresh().catch(()=>{});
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
        for topic in ("/image_raw", "/detr/stats", "/yolo/stats", "/depth/stats", "/colorize/stats", "/system/stats", "/camera/tune"):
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
