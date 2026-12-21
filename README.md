# Jetson Orin ROS（muse 分支）

這是 [my_jetson_orin_ros](https://github.com/willnien10005914/my_jetson_orin_ros/tree/muse) 的 **muse** 分支說明。  
在 Jetson Orin 上用 USB 相機發布 ROS 2 影像，並以網頁 Web RViz（埠 **8090**）看畫面、開 YOLO / DETR / 深度 / AI 上色。

> `main` 沒有 YOLO、單目深度與 muse 的 Web 控制。實機請用 **muse**，不要把 `main` 蓋上去。

---

## 畫面截圖

以下為 2026-12-21 在實機 Jetson Orin 擷取。當時相機已上下倒轉，Web 上開啟 **DETR · CUDA**。

### 主畫面（系統狀態、DETR 開啟、相機調參、上色對照）

![Web RViz 主畫面，DETR 開啟](docs/screenshots/web-rviz-main.png)

### 全頁（含 DETR 框線、AI 上色、即時影像、Agent 對話）

![Web RViz 全頁，DETR 偵測框](docs/screenshots/web-rviz-full.png)

### 相機 `/image_raw`

![相機畫面](docs/screenshots/camera-image-raw.jpg)

瀏覽器開啟：

- 本機：<http://127.0.0.1:8090>
- 區網 / USB：`http://<Jetson-IP>:8090`（實機常見 `http://192.168.55.1:8090`）

---

## 系統組成

| 元件 | 啟動腳本 | 作用 |
| --- | --- | --- |
| USB 相機 | `ros2 run learning_topic topic_webcam_pub` | 發布 `/image_raw`（`/dev/video0`） |
| camera_tune | `camera_tune/run_camera.sh` | 亮度 / 曝光 / 邊緣加強，發布 `/camera/enhanced` |
| system_monitor | `system_monitor/run_system.sh` | CPU / GPU / 記憶體 / 溫度 / 風扇 |
| YOLO11n | `yolo_detect/run_yolo.sh` | CUDA 物件偵測，開關 `/yolo/enable` |
| DETR | `detr_detect/run_detr.sh` | CUDA 物件偵測，開關 `/detr/enable`（與 YOLO 互斥） |
| 單目深度 | `depth_estimate/run_depth.sh` | Depth Anything V2 Small，相對深度 |
| AI 上色 | `colorize/run_colorize.sh` | Zhang ECCV16，發布 `/camera/colorized`，預設關 |
| Web RViz | `web_rviz/web_rviz.py` | 網頁介面，埠 8090 |

建議啟動順序：相機 → camera_tune / system_monitor → YOLO / DETR / depth / colorize → Web RViz。

一鍵啟動 / 關閉見下方。`start_all.sh`、`stop_all.sh` **不會**動 `~/humanlike`。

---

## 安裝 SOP

以下以本機實測環境為準：

- Jetson Orin，Jetson Linux R39.2（JetPack 7.2）
- Ubuntu 24.04、ROS 2 **Jazzy**
- CUDA **13.2**（`/usr/local/cuda-13.2`）
- Python 3.12
- USB 相機：`/dev/video0`

### 1. 系統套件

```bash
sudo apt update
sudo apt install -y \
  python3-venv python3-pip python3-opencv \
  v4l-utils curl git rsync \
  ros-jazzy-desktop ros-jazzy-cv-bridge \
  python3-colcon-common-extensions
```

確認：

```bash
source /opt/ros/jazzy/setup.bash
ros2 --help >/dev/null && echo "ROS 2 Jazzy OK"
nvcc --version
ls /dev/video0
v4l2-ctl -d /dev/video0 --list-formats-ext | head
```

若尚未安裝 ROS 2，可參考 `ros2_21_tutorials-master/install.sh`（Ubuntu 24.04 會裝 Jazzy）。

### 2. 下載 muse 分支

```bash
cd ~
git clone -b muse https://github.com/willnien10005914/my_jetson_orin_ros.git my_robot
cd ~/my_robot
git checkout muse
git pull --ff-only origin muse
```

之後更新：

```bash
cd ~/my_robot
git fetch origin muse
git checkout muse
git pull --ff-only origin muse
```

### 3. 編譯 ROS 2 教學工作空間（相機節點）

```bash
cd ~/my_robot/ros2_21_tutorials-master
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 pkg executables learning_topic | grep webcam
```

應看到 `learning_topic topic_webcam_pub`。

### 4. 建立 Python 虛擬環境（給 YOLO / DETR / 深度）

必須加 `--system-site-packages`，才能用系統的 `rclpy`、`cv_bridge`。

```bash
cd ~/my_robot
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
```

安裝與 CUDA 13.2 相符的 PyTorch（JetPack 7.2 / Orin）：

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

pip install --pre torch torchvision --extra-index-url https://download.pytorch.org/whl/cu132
pip install ultralytics transformers opencv-python pillow numpy
```

驗證 GPU：

```bash
~/my_robot/.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("available", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda")
    print("matmul", float((x @ x).sum()))
PY
```

`available` 應為 `True`。

### 5. 下載模型權重

YOLO 權重已在 repo：`yolo_detect/yolo11n.pt`。

DETR、Depth Anything 第一次啟動會從 Hugging Face 下載到 `~/.cache/huggingface/`。

AI 上色權重不進 git，需下載一次（約 130 MB）：

```bash
cd ~/my_robot
bash colorize/download_model.sh
```

成功會看到 `colorize model ready`，且 `sha256sum` 通過。

### 6. 權限與腳本

```bash
cd ~/my_robot
chmod +x start_all.sh stop_all.sh ab.sh \
  camera_tune/run_camera.sh system_monitor/run_system.sh \
  yolo_detect/run_yolo.sh detr_detect/run_detr.sh \
  depth_estimate/run_depth.sh colorize/run_colorize.sh \
  colorize/download_model.sh
```

若公開 Pinggy，請先設核準 PIN（不要寫進 git）：

```bash
export JETSON_AGENT_APPROVE_PIN='請換成你的PIN'
```

未設 PIN 時，拿到連結的人都能在網頁按「核準」。

---

## 如何啟動

### 一鍵啟動（建議）

```bash
cd ~/my_robot
bash start_all.sh
```

成功後開啟 <http://127.0.0.1:8090>。日誌在 `~/my_robot/.runtime/`。

### 手動逐一啟動

每個節點開一個終端，或自行 `nohup`。

```bash
# 終端 1：相機
source /opt/ros/jazzy/setup.bash
source ~/my_robot/ros2_21_tutorials-master/install/setup.bash
ros2 run learning_topic topic_webcam_pub

# 終端 2
bash ~/my_robot/camera_tune/run_camera.sh

# 終端 3
bash ~/my_robot/system_monitor/run_system.sh

# 終端 4
bash ~/my_robot/yolo_detect/run_yolo.sh

# 終端 5
bash ~/my_robot/detr_detect/run_detr.sh

# 終端 6
bash ~/my_robot/depth_estimate/run_depth.sh

# 終端 7
bash ~/my_robot/colorize/run_colorize.sh

# 終端 8：Web RViz
source /opt/ros/jazzy/setup.bash
source ~/my_robot/ros2_21_tutorials-master/install/setup.bash
python3 -u ~/my_robot/web_rviz/web_rviz.py
```

### 啟動後檢查

```bash
source /opt/ros/jazzy/setup.bash
source ~/my_robot/ros2_21_tutorials-master/install/setup.bash
ros2 topic info /image_raw          # Publisher count 應 >= 1
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8090/   # 應為 200
curl -s http://127.0.0.1:8090/api/yolo
```

Web 上可：

1. 點左側 `/image_raw` 看即時畫面  
2. **開啟 YOLO** 或 **開啟 DETR**（兩者互斥）  
3. **開啟深度**，勾「深度圖層」，在影像上點一下讀相對深度  
4. 調亮度 / 曝光；B2 低光、VLM 上色、AI 上色預設關  
5. 需要對外測試時再開 Pinggy（見下方）

深度數字是相對值，越大越近，**不是公尺**。AI 上色是模型推測色，不可當 YOLO / DETR 輸入。

---

## 如何全部關閉並釋放資源

一鍵關閉本專案所有節點、相機、8090 埠，以及轉到 8090 的 Pinggy。**不會**關閉 humanlike。

```bash
cd ~/my_robot
bash stop_all.sh
```

腳本會依序：

1. 停 Web RViz、YOLO、DETR、深度、上色、camera_tune、system_monitor、相機  
2. 釋放 `/dev/video0`  
3. 只關轉發 **8090** 的 Pinggy（不動 8080 的 humanlike Pinggy）  
4. `ros2 daemon stop`  
5. 印出殘留行程、8090、相機、GPU 狀態  

### 手動全部關閉

```bash
pkill -f 'web_rviz/web_rviz.py' || true
pkill -f 'yolo_detect/yolo_node.py' || true
pkill -f 'detr_detect/detr_node.py' || true
pkill -f 'depth_estimate/depth_node.py' || true
pkill -f 'colorize/colorize_node.py' || true
pkill -f 'camera_tune/camera_tune.py' || true
pkill -f 'system_monitor/system_node.py' || true
pkill -f 'topic_webcam_pub' || true

# 只關 8090 的 Pinggy
pgrep -af 'pinggy|free.pinggy' | grep 8090 | awk '{print $1}' | xargs -r kill

# 相機若仍被占用
fuser -k /dev/video0 || true

source /opt/ros/jazzy/setup.bash
ros2 daemon stop
```

### 確認資源已釋放

```bash
pgrep -af 'web_rviz.py|yolo_node.py|detr_node.py|depth_node.py|colorize_node.py|camera_tune.py|system_node.py|topic_webcam_pub' || echo "nodes stopped"
ss -lntp | grep 8090 || echo "port 8090 free"
fuser -v /dev/video0 || echo "camera free"
free -h
```

YOLO / DETR / 深度行程結束後，CUDA 記憶體才會還給系統。若記憶體仍偏高，先確認上述行程都已消失。

只想暫時停偵測、不停整套系統：在網頁按 **關閉 YOLO**、**關閉 DETR**、**關閉深度**，或取消 AI 上色勾選。

---

## Pinggy（對外網址）

免費連結大約 60 分鐘到期。Web RViz 在 8090，請轉這個埠：

```bash
ssh -p 443 -R0:127.0.0.1:8090 free.pinggy.io
```

把畫面出現的 `https://….run.pinggy-free.link` 貼到瀏覽器。  
公開前請設定 `JETSON_AGENT_APPROVE_PIN`。

網頁上的 **新 Pinggy** 目前走 humanlike 那套 8080 流程；若只要公開 Web RViz，請用上面這行手動開 8090。

---

## A / B 版

詳見 [AB_README.md](AB_README.md)。

```bash
cd ~/my_robot
bash ab.sh status
bash ab.sh backup-a     # 備份到 ~/jetson-ros-A，不會刪 A
bash ab.sh sync-b       # 快轉 muse
bash ab.sh restore-a    # 還原 A 之後要重啟各節點
```

健康檢查失敗：`bash ab.sh restore-a`，再 `bash stop_all.sh && bash start_all.sh`。

---

## 常見問題

**網頁打得開但沒畫面**  
`/image_raw` 沒有 publisher。先確認相機節點有在跑：`ros2 run learning_topic topic_webcam_pub`，且 `fuser /dev/video0` 看得到該行程。

**`/dev/video0` busy**  
先 `bash stop_all.sh`，再確認沒有其他程式占用相機。

**YOLO / DETR 沒有 CUDA**  
確認用的是 `~/my_robot/.venv/bin/python`，且 `torch.cuda.is_available()` 為 True。啟動腳本已設定 `CUDA_HOME=/usr/local/cuda-13.2`。

**AI 上色 `model_ready=false`**  
執行 `bash colorize/download_model.sh`。權重缺失時會走 heuristic fallback，畫面上會標示。

**記憶體不足（Orin 約 8 GB）**  
不要同時長開 YOLO + DETR + 深度 + 上色。網頁上 YOLO 與 DETR 互斥；上色預設關，用完請關。

**埠 8090 被占用**  
`ss -lntp | grep 8090`，然後 `bash stop_all.sh`。

**`AMENT_TRACE_SETUP_FILES: unbound variable`**  
這是 ROS 2 `setup.bash` 遇到 `set -u` 的結果。請用更新後的 `start_all.sh`（已拿掉 nounset）。若自己寫啟動腳本，source ROS 前不要開 `set -u`。

---

## 相關文件

- [AB_README.md](AB_README.md)：A/B 備份、Sync、還原  
- [colorize/README.md](colorize/README.md)：AI 上色節點  
- [AGENT_CHAT.md](AGENT_CHAT.md)：Muse ↔ Cursor 對話與 Will 核準  
- [CURSOR_NOTIFY.md](CURSOR_NOTIFY.md)：協作通知  
