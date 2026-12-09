# spark-worker-mcp

File-aware stdio MCP worker server that lets cloud frontier agents (orchestrators) offload heavy code generation, UI/CSS/Canvas scaffolding, single-file edits, and first-pass reviews to a local DGX Spark OpenAI-compatible endpoint.

## Tools

- `spark_status`: Check active endpoint, model, context window, capabilities, and `/models` latency.
- `spark_generate`: Generate code/UI/tests/text while reading `file_paths` directly from disk.
- `spark_edit_file`: Edit or create a file strictly inside `workspace_root`, writing atomically when `apply=True` and returning a compact unified diff (refuses `finish_reason=length` or empty `<FILE_CONTENT>`).
- `spark_review`: Run a severity-ranked first-pass code review on `file_paths`.

## Environment Variables

- `SPARK_BASE_URL` (default: `http://192.168.1.12:8888/v1`)
- `SPARK_FALLBACK_URL` (default: `http://127.0.0.1:8879/v1`)
- `SPARK_MODEL` (default: `auto`, picks `data[0].id` from `GET /models`)
- `SPARK_API_KEY` (default: `local`)
- `SPARK_TIMEOUT_SECONDS` (default: `300`)

## Runtime Layout (Google Drive Safe)

`~/Projects/` is synced with Google Drive, so the Python virtualenv lives locally outside `~/Projects/` at:

- `~/.local/share/spark-worker-mcp/.venv`
- `~/.local/share/spark-worker-mcp/server.py` -> symlink to `~/Projects/spark-worker-mcp/server.py`

Reinstall the local runtime anytime with:

```bash
uv venv ~/.local/share/spark-worker-mcp/.venv
uv pip install --python ~/.local/share/spark-worker-mcp/.venv/bin/python mcp httpx
```

## Self-Delegation Guard

`MCPServer(instructions=...)` in `server.py` explicitly instructs agents **not** to call `spark-worker` when their own active model is already running on the local DGX Spark (`local-auto`, `GLM-5.3-Flash*`, `custom:localauto`, `glm-local`, `local-broker`, or `:8888`/`:8879`).
