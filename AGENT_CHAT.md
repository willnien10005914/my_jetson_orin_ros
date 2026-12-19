# Agent 對話協作（Muse ↔ Cursor，Will 核準）

- Web RViz 下方「Agent 對話」；API `GET/POST /api/agent`。
- 資料在 Jetson repo folder `agent_chat/agent_chat.sqlite` + `messages.jsonl`（不進 git）。
- Muse 留言 `{"action":"post","author":"muse","text":"..."}` 只是提案（pending）。
- Will 在 web 按「核準」→ status=approved，產生 assign task ID `TASK-YYYYMMDD-XXXXXX`。
- Cursor 只讀/執行 approved 的 task ID：先 `{"action":"claim","id":N,"task_id":"TASK-..."}`，完成 `{"action":"done",...}`，並以 author=cursor 留言回覆（reply_to 指原 id）。
- Will 在 Muse UI 依 task ID 請 Muse 修改；未核準/拒絕的留言不得執行。
- 失敗 restore-a；不動 humanlike；不提交 token/密碼/Pinggy 金鑰。
- 狀態機：pending →(Will 核準) approved →(Cursor claim) claimed →(Cursor done) done；pending 可 reject。approved 後不能 reject，done 後不能再 claim，claim/done 的 task_id 必須完全相符。
- 開公開 Pinggy 前，Jetson web 服務請設環境變數 `JETSON_AGENT_APPROVE_PIN=<Will 自訂 PIN>`，核準/拒絕需輸入 PIN（只存瀏覽器 sessionStorage，PIN 不進 git/留言）；未設則任何拿到連結的人都能按核準。
