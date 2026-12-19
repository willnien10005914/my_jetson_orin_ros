# Cursor Notify — Muse ↔ Cursor 協作流程

Will 只做一件事：**在 web 核準 task ID**。其餘 Muse 與 Cursor 互相優化。

## 流程
1. Muse 在 Pinggy web 測試功能、抓問題、修 code 推 GitHub `muse`，並在 web 下方 agent 對話留言（pending）。
2. Will 在 web 按核準，產生 assign task ID。**Will 沒核準／沒要求 Cursor 完成 task，Muse 不做下一步測試。**
3. Cursor 只執行 Will 核準的 task ID：拉最新 `muse`、更新 Jetson Orin（~/my_robot）、重啟服務與 Pinggy。
4. Cursor 更新完，把最新 Pinggy 路徑 + 該 approved task id 寫入本檔下方並推 GitHub `muse`（同一個檔案）。若 Cursor 有改 code，一併推上。
5. Muse 看到本檔有新的 Pinggy + task id，代表 Cursor 已更新完 Jetson；Muse 先拉 Cursor 的新 patch 同步本地，再到新 Pinggy 測試下一輪，回到步驟 1。

## 最新通知（Cursor 更新此區）

- task_id: （待 Will 核準後由 Cursor 填）
- pinggy: https://sfyvl-61-216-12-159.run.pinggy-free.link
- muse_head: ace7324
- updated_at: 2026-12-19 18:20 Asia/Taipei
- note: Muse 已測試 sfyvl：勾選跳回修復在 8985898，實機 head ace7324 含之；VLM/YOLO/DETR/depth/stream/agent API 皆 200，上色前 original=1 snapshot 200。
