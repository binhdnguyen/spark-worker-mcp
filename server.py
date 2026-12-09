"""MCP stdio worker server for the DGX Spark OpenAI-compatible endpoint."""

from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

SPARK_BASE_URL = os.environ.get("SPARK_BASE_URL", "http://192.168.1.12:8888/v1").rstrip("/")
SPARK_FALLBACK_URL = os.environ.get("SPARK_FALLBACK_URL", "http://127.0.0.1:8879/v1").rstrip("/")
SPARK_MODEL = os.environ.get("SPARK_MODEL", "auto").strip() or "auto"
SPARK_API_KEY = os.environ.get("SPARK_API_KEY", "local").strip() or "local"
SPARK_TIMEOUT_SECONDS = float(os.environ.get("SPARK_TIMEOUT_SECONDS", "300"))

CACHE_TTL_SECONDS = 60.0
MAX_FILE_BYTES = 256 * 1024
MAX_TOTAL_BYTES = 1024 * 1024
MAX_DIFF_LINES = 200
VALID_EFFORTS = {"low", "high", "max"}

BASE_SYSTEM_PROMPT = (
    "You are a fast, precise local coding worker operating inside a multi-agent workflow. "
    "Follow the specification and existing codebase conventions strictly. "
    "Output clean, production-ready code without filler or conversational fluff."
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FILE_CONTENT_RE = re.compile(r"<FILE_CONTENT>\r?\n?(.*?)\r?\n?</FILE_CONTENT>", re.DOTALL)
OUTER_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\r?\n(.*?)\r?\n```\s*$", re.DOTALL)

mcp = MCPServer(
    name="spark-worker",
    instructions=(
        "Local DGX Spark coding worker backed by the :8888 OpenAI-compatible endpoint "
        "(with :8879 local-auto fallback). Pass file paths rather than pasting file contents. "
        "Do NOT call spark-worker tools if your own active model is already a local DGX Spark model "
        "(local-auto, GLM-5.3-Flash*, custom:localauto, glm-local, local-broker, or anything routed "
        "to :8888/:8879) — write and edit files directly with native tools instead to avoid "
        "self-delegation on the same GPU."
    ),
)


@dataclass
class EndpointState:
    base_url: str
    model_id: str
    model_meta: dict[str, Any]
    fetched_at: float
    latency_ms: float


_endpoint_cache: EndpointState | None = None


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {SPARK_API_KEY}",
        "Content-Type": "application/json",
    }


def _http_client(read_timeout: float | None = None) -> httpx.AsyncClient:
    timeout = httpx.Timeout(
        connect=5.0,
        read=SPARK_TIMEOUT_SECONDS if read_timeout is None else read_timeout,
        write=30.0,
        pool=10.0,
    )
    return httpx.AsyncClient(timeout=timeout, headers=_headers())


async def _probe_models(base_url: str) -> EndpointState:
    start = time.perf_counter()
    async with _http_client(read_timeout=15.0) as client:
        resp = await client.get(f"{base_url}/models")
        resp.raise_for_status()
        payload = resp.json()
    latency_ms = round((time.perf_counter() - start) * 1000.0, 1)

    models = payload.get("data") or []
    if not models:
        raise RuntimeError(f"Endpoint {base_url}/models returned no models.")

    selected = models[0]
    if SPARK_MODEL != "auto":
        match = next((m for m in models if m.get("id") == SPARK_MODEL), None)
        selected = match if match is not None else {"id": SPARK_MODEL}

    return EndpointState(
        base_url=base_url,
        model_id=str(selected["id"]),
        model_meta=selected,
        fetched_at=time.monotonic(),
        latency_ms=latency_ms,
    )


async def _resolve_endpoint(force_refresh: bool = False) -> EndpointState:
    global _endpoint_cache
    now = time.monotonic()
    if not force_refresh and _endpoint_cache is not None and (now - _endpoint_cache.fetched_at) < CACHE_TTL_SECONDS:
        return _endpoint_cache

    candidates = [SPARK_BASE_URL]
    if SPARK_FALLBACK_URL and SPARK_FALLBACK_URL != SPARK_BASE_URL:
        candidates.append(SPARK_FALLBACK_URL)

    errors: list[str] = []
    for url in candidates:
        try:
            state = await _probe_models(url)
            _endpoint_cache = state
            return state
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.HTTPError, RuntimeError) as exc:
            errors.append(f"{url}: {exc}")

    raise RuntimeError("Unable to reach any Spark endpoint: " + " | ".join(errors))


def _strip_think(text: str) -> str:
    return THINK_BLOCK_RE.sub("", text).strip()


def _format_stats(state: EndpointState, payload: dict[str, Any], elapsed_s: float) -> str:
    usage = payload.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens", "?")
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", "?")
    completion_tokens = usage.get("completion_tokens", "?")
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", "?")
    tps = (payload.get("tensorfold") or {}).get("tokens_per_second")
    tps_part = f", {tps:.1f} tok/s" if isinstance(tps, (int, float)) else ""
    return (
        f"[spark-worker] model={state.model_id} endpoint={state.base_url} "
        f"prompt={prompt_tokens} (cached={cached_tokens}) "
        f"completion={completion_tokens} (reasoning={reasoning_tokens}) "
        f"time={elapsed_s:.2f}s{tps_part}"
    )


async def _chat_completion(
    messages: list[dict[str, str]],
    effort: str | None = None,
    max_tokens: int = 8192,
    temperature: float | None = None,
) -> tuple[str, str, str]:
    state = await _resolve_endpoint(force_refresh=False)

    body: dict[str, Any] = {
        "model": state.model_id,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if effort and effort in VALID_EFFORTS:
        body["reasoning_effort"] = effort
    if temperature is not None:
        body["temperature"] = temperature

    async def _send(active_state: EndpointState, req_body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        async with _http_client() as client:
            resp = await client.post(f"{active_state.base_url}/chat/completions", json=req_body)
            if resp.status_code == 400 and "reasoning_effort" in req_body and "reasoning_effort" in resp.text:
                retry_body = dict(req_body)
                retry_body.pop("reasoning_effort", None)
                resp = await client.post(f"{active_state.base_url}/chat/completions", json=retry_body)
            resp.raise_for_status()
            return resp.json(), time.perf_counter() - t0

    try:
        payload, elapsed_s = await _send(state, body)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        state = await _resolve_endpoint(force_refresh=True)
        body["model"] = state.model_id
        payload, elapsed_s = await _send(state, body)

    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices returned by {state.base_url}: {json.dumps(payload)[:400]}")

    choice = choices[0]
    message = choice.get("message") or {}
    raw_content = message.get("content") or ""
    content = _strip_think(raw_content)
    finish_reason = str(choice.get("finish_reason") or "unknown")
    stats_line = _format_stats(state, payload, elapsed_s)
    return content, finish_reason, stats_line


def _read_files_block(file_paths: list[str] | None) -> str:
    if not file_paths:
        return ""

    blocks: list[str] = []
    total_bytes = 0
    for raw_path in file_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a regular file: {path}")

        raw_bytes = path.read_bytes()
        if len(raw_bytes) > MAX_FILE_BYTES:
            raise ValueError(
                f"File exceeds per-file limit ({len(raw_bytes)} > {MAX_FILE_BYTES} bytes): {path}"
            )
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError(
                f"Total context exceeds limit ({total_bytes} > {MAX_TOTAL_BYTES} bytes) at: {path}"
            )

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from exc

        blocks.append(f"=== FILE: {path} ===\n{text}\n=== END FILE ===")

    return "\n\n".join(blocks)


def _extract_file_content(raw_output: str) -> str:
    match = FILE_CONTENT_RE.search(raw_output)
    if match:
        return match.group(1)
    fence_match = OUTER_FENCE_RE.match(raw_output)
    if fence_match:
        return fence_match.group(1)
    return ""


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _compact_diff(old_text: str, new_text: str, label: str) -> tuple[str, int]:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            n=3,
        )
    )
    total = len(diff_lines)
    if total == 0:
        return "(no changes)", 0
    if total <= MAX_DIFF_LINES:
        return "".join(diff_lines).rstrip("\n"), total
    head = "".join(diff_lines[:MAX_DIFF_LINES]).rstrip("\n")
    return f"{head}\n... ({total - MAX_DIFF_LINES} more diff lines truncated)", total


@mcp.tool()
async def spark_status() -> str:
    """Check health, active model, context window, and latency of the DGX Spark endpoint."""
    try:
        state = await _resolve_endpoint(force_refresh=True)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)}, indent=2)

    meta = state.model_meta
    caps = meta.get("capabilities") or {}
    summary = {
        "ok": True,
        "endpoint": state.base_url,
        "model": state.model_id,
        "owned_by": meta.get("owned_by"),
        "context_length": meta.get("context_length") or meta.get("max_model_len"),
        "reasoning": meta.get("reasoning"),
        "capabilities": {
            "prompt_cache": caps.get("prompt_cache"),
            "thinking_switch": caps.get("thinking_switch"),
            "vision": caps.get("vision"),
            "structures": caps.get("structures"),
        },
        "latency_ms": state.latency_ms,
    }
    return json.dumps(summary, indent=2)


@mcp.tool()
async def spark_generate(
    task: str,
    file_paths: list[str] | None = None,
    system_hint: str = "",
    effort: str = "low",
    max_tokens: int = 8192,
    temperature: float | None = None,
) -> str:
    """Generate code, UI, tests, or text using DGX Spark, reading any file_paths directly from disk.

    effort: 'low' (default, fast boilerplate/UI), 'high', or 'max'.
    """
    try:
        files_context = _read_files_block(file_paths)
    except Exception as exc:
        return f"ERROR reading file_paths: {exc}"

    system_prompt = BASE_SYSTEM_PROMPT
    if system_hint.strip():
        system_prompt = f"{BASE_SYSTEM_PROMPT}\n\nAdditional guidance:\n{system_hint.strip()}"

    user_parts: list[str] = []
    if files_context:
        user_parts.append(f"Context files:\n\n{files_context}")
    user_parts.append(f"Task:\n{task}")

    try:
        content, finish_reason, stats_line = await _chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ],
            effort=effort,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except Exception as exc:
        return f"ERROR calling Spark endpoint: {exc}"

    if not content and finish_reason == "length":
        return (
            "WARNING: Empty content because output hit max_tokens while thinking/generating "
            "(finish_reason=length). Lower effort (e.g. 'low') or increase max_tokens.\n"
            f"{stats_line}"
        )

    suffix = f"\n\n{stats_line}"
    if finish_reason == "length":
        suffix = f"\n\nWARNING: Output truncated (finish_reason=length); raise max_tokens.\n{stats_line}"
    return f"{content}{suffix}"


@mcp.tool()
async def spark_edit_file(
    target_path: str,
    instruction: str,
    workspace_root: str,
    context_paths: list[str] | None = None,
    apply: bool = False,
    effort: str = "high",
    max_tokens: int = 16384,
) -> str:
    """Create or edit target_path inside workspace_root using DGX Spark, returning a compact unified diff.

    Set apply=True to write atomically to disk; apply=False returns a preview diff only.
    """
    root = Path(workspace_root).expanduser().resolve()
    target = Path(target_path).expanduser().resolve()
    if not target.is_relative_to(root):
        return f"REFUSED: target_path ({target}) is outside workspace_root ({root})."

    try:
        extra_context = _read_files_block(context_paths)
    except Exception as exc:
        return f"ERROR reading context_paths: {exc}"

    existed = target.exists()
    if existed:
        if not target.is_file():
            return f"ERROR: target_path is not a regular file: {target}"
        raw_bytes = target.read_bytes()
        if len(raw_bytes) > MAX_FILE_BYTES:
            return f"ERROR: target_path exceeds {MAX_FILE_BYTES} bytes limit ({len(raw_bytes)} bytes)."
        try:
            old_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return f"ERROR: target_path is not valid UTF-8 text: {target}"
    else:
        old_text = ""

    system_prompt = (
        f"{BASE_SYSTEM_PROMPT}\n"
        "You are editing or creating a single file. Return the COMPLETE updated file wrapped "
        "strictly inside <FILE_CONTENT> and </FILE_CONTENT> tags, with NO text, commentary, "
        "or markdown fences outside those tags."
    )

    user_parts: list[str] = []
    if extra_context:
        user_parts.append(f"Read-only context files:\n\n{extra_context}")
    if existed:
        user_parts.append(f"Target file to edit ({target}):\n=== CURRENT FILE ===\n{old_text}\n=== END CURRENT FILE ===")
    else:
        user_parts.append(f"Target file to create (does not exist yet): {target}")
    user_parts.append(
        f"Edit instruction:\n{instruction}\n\n"
        "Output ONLY <FILE_CONTENT>\n...complete file...\n</FILE_CONTENT>."
    )

    try:
        raw_reply, finish_reason, stats_line = await _chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ],
            effort=effort,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        return f"ERROR calling Spark endpoint: {exc}"

    if finish_reason == "length":
        return (
            "REFUSED: Model output hit max_tokens (finish_reason=length); file was NOT modified. "
            "Increase max_tokens or split the edit.\n"
            f"{stats_line}"
        )

    new_text = _extract_file_content(raw_reply)
    if not new_text.strip():
        return (
            "REFUSED: Could not extract non-empty <FILE_CONTENT> from worker response; file was NOT modified.\n"
            f"{stats_line}"
        )

    if (old_text.endswith("\n") or not existed) and not new_text.endswith("\n"):
        new_text = new_text + "\n"

    old_lines = len(old_text.splitlines())
    new_lines = len(new_text.splitlines())
    rel_label = str(target.relative_to(root))
    diff_text, diff_count = _compact_diff(old_text, new_text, rel_label)

    if apply:
        try:
            _atomic_write_text(target, new_text)
        except Exception as exc:
            return f"ERROR writing {target}: {exc}\n{stats_line}"
        status = "APPLIED"
    else:
        status = "PREVIEW (not written; pass apply=True to write)"

    return (
        f"STATUS: {status}\n"
        f"PATH: {target}\n"
        f"LINES: {old_lines} -> {new_lines} (delta {new_lines - old_lines:+d}), diff_lines={diff_count}\n"
        f"```diff\n{diff_text}\n```\n"
        f"{stats_line}"
    )


@mcp.tool()
async def spark_review(
    file_paths: list[str],
    focus: str = "bugs, edge cases, regressions, error handling",
    effort: str = "high",
    max_tokens: int = 4096,
) -> str:
    """Run a first-pass code review on file_paths using DGX Spark."""
    if not file_paths:
        return "ERROR: file_paths must contain at least one file."

    try:
        files_context = _read_files_block(file_paths)
    except Exception as exc:
        return f"ERROR reading file_paths: {exc}"

    system_prompt = (
        f"{BASE_SYSTEM_PROMPT}\n"
        "You are performing a concise, high-signal code review. Group findings by severity "
        "(Critical, Warning, Note), cite exact file paths and line/symbol names, and give "
        "concrete fixes. Do not pad with generic praise."
    )
    user_prompt = f"Review focus: {focus}\n\nFiles to review:\n\n{files_context}"

    try:
        content, finish_reason, stats_line = await _chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            effort=effort,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        return f"ERROR calling Spark endpoint: {exc}"

    if not content and finish_reason == "length":
        return (
            "WARNING: Empty review because output hit max_tokens (finish_reason=length). "
            "Lower effort or increase max_tokens.\n"
            f"{stats_line}"
        )

    return f"{content}\n\n{stats_line}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
