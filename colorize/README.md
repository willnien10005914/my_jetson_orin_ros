# AI 上色 colorize node

camera 畫面近乎無色彩時，用 AI 模型預測顏色（推測色，非真實測量）。

- Node：`colorize_node.py`，訂閱 `/image_raw`（RELIABLE depth5），
  發布 `/camera/colorized`（bgr8）與 `/colorize/stats`（JSON）。
- 開關：Bool `/colorize/enable`（TRANSIENT_LOCAL），**預設關**；
  web RViz 有「AI 上色預測」勾選（`/api/colorize`）。
- 模型：Zhang et al. ECCV 2016 colorization（Lab L → 預測 ab），
  OpenCV DNN 224×224，優先 CUDA FP16、退 CPU。**開啟時才 lazy load**，
  關閉不佔記憶體。
- 權重不在 git：Jetson 上跑一次 `bash colorize/download_model.sh`
  （約 130 MB 到 `colorize/models/`，已 gitignore）。權重缺失時
  node 發布 heuristic fallback，stats `source=fallback-heuristic`、
  `model_ready=false` 明講，不假裝 AI。
- 跳幀：每 `COLORIZE_EVERY` 幀（預設 3）跑一次模型，跳幀重用
  快取色度套到當前全解析度亮度；`COLORIZE_SATURATION` 預設 1.35。
- 只供顯示：**不餵 YOLO/DETR**，預測色不可當偵測依據。
- AB 可還原：取消勾選即關；或 `bash ab.sh restore-a`。
- 啟動：`bash colorize/run_colorize.sh`（或 user service `colorize`）。

驗收：勾選後 `/api/colorize` 的 `model_ready=true`、
`source=zhang-eccv16-*`、`inferences/published` 增加、
`saturation_after > saturation_before`、`/camera/colorized`
有畫面且 camera_hz 不掉；取消勾選即停。
