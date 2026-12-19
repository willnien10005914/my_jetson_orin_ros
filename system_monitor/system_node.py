#!/usr/bin/env python3
"""Publish Jetson CPU, GPU, memory, temperature, fan, and power mode."""

import glob
import os
import re
import subprocess
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

import json

MODE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    durability=DurabilityPolicy.VOLATILE,
)


def read_text(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read().strip()


def hwmon(name):
    for path in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if read_text(path + "/name") == name:
                return path
        except OSError:
            continue
    return None


def load_modes():
    text = read_text("/etc/nvpmodel.conf")
    modes = []
    for match in re.finditer(r"POWER_MODEL ID=(\d+) NAME=([A-Za-z0-9_]+)", text):
        modes.append({"id": int(match.group(1)), "name": match.group(2)})
    return modes


def thermal_c(name):
    for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            if read_text(zone + "/type") == name:
                return round(int(read_text(zone + "/temp")) / 1000.0, 1)
        except (OSError, ValueError):
            continue
    return None


class SystemNode(Node):
    def __init__(self):
        super().__init__("system_monitor")
        self.modes = load_modes()
        self.allowed = {item["id"] for item in self.modes}
        self.cpu_sample = None
        self.mode_message = ""
        self.applying = False
        self.lock = threading.Lock()
        self.create_subscription(String, "/system/mode", self.on_mode, MODE_QOS)
        self.publisher = self.create_publisher(String, "/system/stats", 10)
        self.create_timer(1.0, self.publish_stats)
        self.get_logger().info("system monitor ready")

    def on_mode(self, message):
        try:
            mode_id = int(str(message.data).strip())
        except ValueError:
            self.mode_message = "模式必須是數字"
            return
        if mode_id not in self.allowed:
            self.mode_message = f"沒有這個模式: {mode_id}"
            return
        threading.Thread(target=self.apply_mode, args=(mode_id,), daemon=True).start()

    def apply_mode(self, mode_id):
        with self.lock:
            self.applying = True
            self.mode_message = "切換中"
        try:
            result = subprocess.run(
                ["sudo", "-n", "/usr/sbin/nvpmodel", "-m", str(mode_id)],
                capture_output=True,
                text=True,
                timeout=40,
            )
            detail = (result.stdout + result.stderr).strip()
            name = next(item["name"] for item in self.modes if item["id"] == mode_id)
            if result.returncode == 0:
                note = f"已切到 {name}"
                if detail:
                    note = f"{note}: {detail}"
            else:
                note = detail or f"nvpmodel 結束代碼 {result.returncode}"
            with self.lock:
                self.mode_message = note[:300]
            self.get_logger().info(self.mode_message)
        except Exception as exc:
            with self.lock:
                self.mode_message = str(exc)
            self.get_logger().error(self.mode_message)
        finally:
            with self.lock:
                self.applying = False

    def cpu_percent(self):
        parts = [int(value) for value in read_text("/proc/stat").splitlines()[0].split()[1:]]
        idle = parts[3] + parts[4]
        total = sum(parts)
        percent = None
        if self.cpu_sample is not None:
            delta_total = total - self.cpu_sample[0]
            delta_idle = idle - self.cpu_sample[1]
            if delta_total > 0:
                percent = round(100.0 * (1.0 - delta_idle / delta_total), 1)
        self.cpu_sample = (total, idle)
        return percent

    def current_mode(self):
        result = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        mode_id = None
        mode_name = None
        for line in lines:
            if line.isdigit():
                mode_id = int(line)
            elif line.startswith("NV Power Mode:"):
                mode_name = line.split(":", 1)[1].strip()
        if mode_id is not None and mode_name is None:
            mode_name = next((item["name"] for item in self.modes if item["id"] == mode_id), None)
        return mode_id, mode_name

    def snapshot(self):
        mem = {}
        for line in read_text("/proc/meminfo").splitlines():
            key, value = line.split(":", 1)
            mem[key] = int(value.strip().split()[0])
        total_mb = round(mem["MemTotal"] / 1024)
        available_mb = round(mem["MemAvailable"] / 1024)
        used_mb = total_mb - available_mb
        cpu_mhz = round(int(read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")) / 1000)
        gpu_load = int(read_text("/sys/devices/platform/17000000.gpu/load"))
        gpu_hz = int(read_text("/sys/devices/platform/17000000.gpu/devfreq_dev/cur_freq"))
        fan = hwmon("pwmfan")
        tach = hwmon("pwm_tach")
        pwm = int(read_text(fan + "/pwm1")) if fan else None
        rpm = int(read_text(tach + "/rpm")) if tach else None
        mode_id, mode_name = self.current_mode()
        with self.lock:
            applying = self.applying
            message = self.mode_message
        return {
            "cpu": {
                "percent": self.cpu_percent(),
                "mhz": cpu_mhz,
                "cores": os.cpu_count() or 0,
            },
            "gpu": {
                "percent": round(gpu_load / 10.0, 1),
                "mhz": round(gpu_hz / 1_000_000),
            },
            "memory": {
                "used_mb": used_mb,
                "total_mb": total_mb,
                "percent": round(100.0 * used_mb / total_mb, 1) if total_mb else None,
            },
            "temperature": {
                "cpu_c": thermal_c("cpu-thermal"),
                "gpu_c": thermal_c("gpu-thermal"),
                "tj_c": thermal_c("tj-thermal"),
            },
            "fan": {
                "rpm": rpm,
                "pwm_percent": None if pwm is None else round(100.0 * pwm / 255.0, 1),
            },
            "mode_id": mode_id,
            "mode_name": mode_name,
            "modes": self.modes,
            "applying": applying,
            "mode_message": message,
        }

    def publish_stats(self):
        try:
            payload = self.snapshot()
        except Exception as exc:
            payload = {"error": str(exc), "modes": self.modes}
            self.get_logger().error(str(exc))
        message = String()
        message.data = json.dumps(payload)
        self.publisher.publish(message)


def main():
    rclpy.init()
    node = SystemNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
