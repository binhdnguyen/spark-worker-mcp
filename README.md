# Spark Worker MCP

Delegate boilerplate, UI scaffolding, test generation, and first-pass reviews from a cloud coding agent to a local model. The cloud agent stays in charge of planning and verification.

```text
Codex / Claude Code / Antigravity
    → Spark Worker MCP (stdio, runs on your workstation)
    → OpenAI-compatible model endpoint (DGX Spark or another host)
```

The agent passes a task and file paths. The worker reads those files on your workstation and sends their contents to your model endpoint. This can reduce cloud usage by moving the first draft, review, and related file context to local inference. Orchestration, reading results, and follow-up still use the cloud subscription. Savings depend on the task and how much output you bring back.

## 1. Prepare a model endpoint

Use a server that exposes `GET /v1/models` and `POST /v1/chat/completions`. For DGX Spark, see the [GLM-5.3-Flash 1210 recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark) for deployment steps and model and drafter licenses.

Set the URL to your own server's address, including `/v1`. If the server runs on another machine, replace the loopback address in this command and the client examples.

```bash
export SPARK_BASE_URL="http://127.0.0.1:8888/v1"
curl -fsS "$SPARK_BASE_URL/models"
```

If your endpoint requires authentication, pass `SPARK_API_KEY` in the MCP process environment and use the same bearer key for your connectivity check. File contents and instructions go to the selected endpoint, so use one you trust.

## 2. Install the worker

Run this where your project files live. Requires Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). If needed, uv downloads Python 3.11.

```bash
git clone https://github.com/binhdnguyen/spark-worker-mcp.git "$HOME/spark-worker-mcp"
cd "$HOME/spark-worker-mcp"
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r pyproject.toml
```

In the client configuration, use the absolute path to the clone and the model URL from step 1.

## 3. Connect a coding agent

### Codex

Add to `~/.codex/config.toml`. See the [Codex MCP guide](https://developers.openai.com/codex/mcp).

```toml
[mcp_servers.spark-worker]
command = "/absolute/path/to/spark-worker-mcp/.venv/bin/python"
args = ["/absolute/path/to/spark-worker-mcp/server.py"]
tool_timeout_sec = 330

[mcp_servers.spark-worker.env]
SPARK_BASE_URL = "http://127.0.0.1:8888/v1"
```

### Claude Code

Run this in the shell where you exported `SPARK_BASE_URL`. See the [Claude Code MCP guide](https://code.claude.com/docs/en/mcp).

```bash
repo="$HOME/spark-worker-mcp"
claude mcp add --scope user --env "SPARK_BASE_URL=$SPARK_BASE_URL" \
  --transport stdio spark-worker -- "$repo/.venv/bin/python" "$repo/server.py"
```

### Antigravity

Merge this entry into `mcpServers` in `~/.gemini/config/mcp_config.json`. See the [Antigravity MCP guide](https://antigravity.google/docs/mcp).

```json
{
  "mcpServers": {
    "spark-worker": {
      "command": "/absolute/path/to/spark-worker-mcp/.venv/bin/python",
      "args": ["/absolute/path/to/spark-worker-mcp/server.py"],
      "env": {
        "SPARK_BASE_URL": "http://127.0.0.1:8888/v1"
      }
    }
  }
}
```

Restart or reload your client. Ask it to call `spark_status` and report the model and endpoint. Then ask it to call `spark_generate` for a one-line Python function to confirm inference works.

## 4. Delegate work

To make the recipe discoverable, copy the [optional skill folder](skills/spark-worker) into your client's skill directory, such as `~/.agents/skills/` for Codex or `~/.claude/skills/` for Claude Code. You can also start with this prompt:

> Use spark-worker to draft tests for the parser. Pass the parser and its existing tests as absolute file paths. Return a short list of cases, then inspect and run the tests yourself.

| Tool | What it does |
| --- | --- |
| `spark_status` | Reports model, advertised capabilities, and `/models` latency. |
| `spark_generate` | Returns a draft using optional `file_paths` as context. |
| `spark_edit_file` | Previews a single-file edit by default. Set `apply=true` to write it and get a compact diff. |
| `spark_review` | Reviews selected files and groups feedback by severity. |

Pass a small set of relevant files and ask for concise output. When writing code, have the cloud agent inspect the result and run relevant tests. Context inputs must be UTF-8, up to 256 KiB per file and 1 MiB per context list. The edit tool checks the target against the caller-supplied workspace root. Run this worker with a trusted MCP client.

### Configuration reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `SPARK_BASE_URL` | `http://127.0.0.1:8888/v1` | Primary endpoint. |
| `SPARK_FALLBACK_URL` | Unset | Optional fallback for endpoint discovery and reconnects, such as `http://127.0.0.1:8879/v1`. |
| `SPARK_MODEL` | `auto` | Uses the first advertised model. Set an ID to select one explicitly. |
| `SPARK_API_KEY` | `local` | Bearer key for the configured endpoint or endpoints. |
| `SPARK_TIMEOUT_SECONDS` | `300` | Generation read timeout in seconds. |

## License

[MIT](LICENSE)
