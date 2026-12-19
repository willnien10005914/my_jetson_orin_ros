# Jetson Orin ROS A/B 與優化（B 版第一輪）

## ⚠️ 順序不可顛倒
`muse` 已包含 YOLO11n、單目深度與 web RViz 的偵測／深度控制。
`main`（5da672b）沒有這些功能。**不要把 `main` sync 上實機**，會倒退功能。
`./ab.sh sync-b` 只快轉 `muse`。

1. **先備份 A**（在 Jetson、repo 目錄內）：
   ```bash
   ./ab.sh backup-a            # 快照到 ~/jetson-ros-A，永不刪除
   git checkout -b slot-a
   git add -A && git commit -m "A版: 實機快照"
   git push origin slot-a      # A 版封存上 GitHub
   ```
2. **B 版疊在 A 之上**：把 `muse` 分支的變更合併進 A 的 code
   （保留 YOLO/depth），不要整份覆蓋。
3. 部署後用 web RViz 或 Muse 空間的 AB 按鈕操作：
   `備份 A / Sync B / 還原 A / 重啟 ROS / 新 Pinggy`（`POST /api/ab {action}`）。
4. 健康檢查失敗 → `./ab.sh restore-a && ./ab.sh restart-ros`。

## B 版第一輪變更（muse 分支）
- MJPEG `STREAM_INTERVAL` 0.12s → 0.04s（原上限 8.3 FPS）
- 串流縮放 960×720、JPEG q70；串流以 frame count 去重，不重送同一張，
  每段帶 Content-Length（修 snapshot/串流截斷與頻寬浪費）
- 影像 QoS：RELIABLE depth=5 → BEST_EFFORT depth=1（web_rviz / camera_tune / detr）
- DETR 輸入 640 → 512、預設關（記憶體約 79%，DETR+YOLO+Depth 常駐）
- 畫面品質評分 `quality_score`（320px 縮圖算模糊/亮度/對比，不拖 FPS）；
  真 VLM 由 Muse 空間低頻抽幀評分（0–100 + 建議）
- web AB 端點 `/api/ab`（GET 狀態、POST backup-a/sync-b/restore-a/restart-ros/new-pinggy）
  與 web RViz 上的 AB 按鈕列
- `ab.sh`：status / backup-a / sync-b / restore-a / restart-ros /
  new-pinggy / pinggy-loop（每 50 分鐘換新，Pinggy 免費連結約 60 分鐘到期）

## 已知瓶頸（2026-12-19 實測）
- YOLO 推論約 35–39ms 不是瓶頸；相機 6.6–10.2 Hz 不穩、串流間隔與
  全解析度編碼才是 FPS 上限。B 版先解串流/QoS/編碼，之後再看相機源頭。
- 畫面嚴重欠曝（mean_luma 約 55、contrast 約 4.6、曝光已滿、gain 180）：
  先補光，VLM 評分約 15/100；軟體增強（CLAHE/edge）救不了光子不足。
- 實機 API 間歇空回應、snapshot 傳輸截斷：B 版串流去重+Content-Length
  與 ThreadingHTTPServer 應改善；部署後以 Muse 空間輪詢紀錄驗證。

## Pinggy
- 免費連結約 60 分鐘到期，50 分鐘先換：`./ab.sh pinggy-loop` 或 web 按鈕。
- 新網址要貼回 Muse 空間「Pinggy 連線」欄並開始計時。
- `ab.sh new-pinggy` 目前假設 `~/humanlike/pinggy.sh` 存在；若 Jetson 上
  Pinggy 啟動方式不同，改 ab.sh 裡那一行。

## B2 低光增強
- 預設關；先 sync B 量 FPS 基準，再在 web 勾「B2 低光 AI 增強」開。
- 只作用 web 顯示串流，不餵 YOLO/DETR；每 3 幀全處理（自適應 gamma+LAB CLAHE+飽和），跳幀只套 LUT。顏色為推測。
- 關閉勾選或 restore-a 即還原。真 VLM/大模型未下載，需 Will 核準。

## VLM 判斷並上色 (B3)
- web 勾選「VLM 判斷畫面並上色」預設關；每 5 秒 320px 抽幀判斷場景/亮度/色彩，參數（gamma_target/saturation/warmth）驅動 B2 上色，只作用顯示串流，不餵 YOLO/DETR。
- /api/vlm GET/POST；取消勾選即關，restore-a 可還原。
- 真 VLM：設 JETSON_VLM_CMD（吃 JPEG 路徑、印 JSON），模型下載需 Will 核準；建議 SmolVLM-256M 或 Qwen2-VL-2B INT4（Orin 記憶體緊，優先 SmolVLM）。

## YOLO11n 與單目深度（muse）
- `yolo_detect/run_yolo.sh`：CUDA 上跑 YOLO11n，訂閱 `/image_raw`，開關為 `/yolo/enable`，統計在 `/yolo/stats`。權重是同目錄的 `yolo11n.pt`。
- `depth_estimate/run_depth.sh`：Depth Anything V2 Small，開關為 `/depth/enable`，點選座標走 `/depth/click`，彩色深度圖在 `/depth/image`。數字是相對深度，越大越近，不是公尺。模型由 Hugging Face 快取載入。
- web RViz（埠 8090）可開 YOLO 或 DETR（兩者互斥）、開深度圖層，並在畫面上點一下讀該處深度。
- 這三個程序與 `camera_tune`、`detr_detect`、`system_monitor` 目前是直接啟動，不是 user systemd 服務。
