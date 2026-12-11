---
name: spark-worker
description: Delegate larger coding drafts, single-file implementation, and first-pass review to the configured Spark Worker MCP endpoint.
---

# Spark Worker

Use this workflow when your active model is a cloud model and the task has a clear scope. Skip delegation if you already run on the same local endpoint or if the change is small.

1. Call `spark_status` to check the worker. Continue with your own tools if the worker is unavailable.
2. Give the worker a concrete task, acceptance criteria, and a short list of absolute context paths.
3. Use `spark_generate` for drafts, `spark_edit_file` for a single-file change, or `spark_review` for a focused first pass.
4. When editing, pass the repository root as `workspace_root`. Use `apply=false` to preview or `apply=true` when the user has authorized the edit.
5. Inspect the result or the applied diff, run relevant checks, and fix anything the worker missed.
