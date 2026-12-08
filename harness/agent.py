"""Minimal tool-using agent (stand-in for the course's Spartacus harness).

One agent run = one task. The model (via OpenRouter's OpenAI-compatible API)
sees a fixed system prompt and the task path, and may call read_file, grep,
list_files, bash and write_file inside a private copy of the dataset's env/.
It stops when it replies without tool calls or after MAX_STEPS requests.
Every tool output passes through an optional `postprocess(tool, args, out)`
hook, which is where content-level reuse plugs in.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = os.environ.get("AGENT_MODEL", "google/gemini-3.5-flash-lite")
MAX_STEPS = 20
MAX_TOOL_CHARS = 20_000
URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM = """You are an autonomous agent working inside a sandboxed directory (your working directory).
Use the tools to inspect files and solve the task described below.
When done, write the final answer as JSON to answer.json in the working directory using write_file,
using EXACTLY the JSON keys and format required by the instructions, then reply with a short
confirmation and no tool call. Be careful and exact: the answer is checked automatically."""

TOOLS = [
    {"name": "list_files", "description": "List files under a directory (recursive).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}},
    {"name": "read_file", "description": "Read a text file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "grep", "description": "Search for a regular expression in a file or directory (recursive). "
                                    "Returns matching lines as path:line:text.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                    "required": ["pattern"]}},
    {"name": "bash", "description": "Run a shell command in the working directory and return stdout/stderr.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "write_file", "description": "Write text content to a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}},
]


def load_api_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for d in [Path.cwd(), *Path.cwd().parents]:
        env = d / ".env"
        if env.is_file():
            for line in env.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or any parent .env")


class Sandbox:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def path(self, p: str | None) -> Path:
        q = (self.root / (p or ".")).resolve()
        if q != self.root and self.root not in q.parents:
            raise ValueError(f"path outside working directory: {p}")
        return q

    def run(self, name: str, args: dict) -> str:
        try:
            if name == "list_files":
                base = self.path(args.get("path"))
                files = sorted(str(f.relative_to(self.root)) for f in base.rglob("*") if f.is_file())
                return "\n".join(files) or "(empty)"
            if name == "read_file":
                return self.path(args["path"]).read_text()
            if name == "grep":
                base, rx = self.path(args.get("path")), re.compile(args["pattern"])
                hits = []
                for f in ([base] if base.is_file() else sorted(base.rglob("*"))):
                    if f.is_file():
                        for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                            if rx.search(line):
                                hits.append(f"{f.relative_to(self.root)}:{i}:{line}")
                return "\n".join(hits) or "(no matches)"
            if name == "bash":
                r = subprocess.run(args["command"], shell=True, cwd=self.root, capture_output=True,
                                   text=True, timeout=30)
                return (r.stdout + r.stderr) or f"(exit {r.returncode}, no output)"
            if name == "write_file":
                p = self.path(args["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(args["content"])
                return f"wrote {len(args['content'])} chars to {args['path']}"
            return f"unknown tool {name}"
        except Exception as e:  # tool errors are reported back to the model
            return f"error: {type(e).__name__}: {e}"


def chat(messages: list, key: str, seed: int) -> dict:
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0, "seed": seed,
                       "tools": [{"type": "function", "function": t} for t in TOOLS]}).encode()
    for attempt in range(6):
        req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}",
                                                 "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())
            if "choices" in data:
                return data
            err = data
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            err = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f"OpenRouter request failed: {err}")


def run_agent(workdir: Path, task_rel: str, postprocess=None, seed: int = 0) -> dict:
    """Run one task; returns metrics. answer.json (if any) is left in workdir."""
    key, box = load_api_key(), Sandbox(workdir)
    instructions = (workdir / "INSTRUCTIONS.md").read_text()
    task = (workdir / task_rel).read_text()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"## INSTRUCTIONS.md\n\n{instructions}\n\n## Task ({task_rel})\n\n"
                                            f"```json\n{task}```\n\nSolve it and write answer.json."}]
    m = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0,
         "postprocess_s": 0.0, "tool_chars_raw": 0, "tool_chars_sent": 0}
    for _ in range(MAX_STEPS):
        data = chat(messages, key, seed)
        m["requests"] += 1
        u = data.get("usage", {})
        m["input_tokens"] += u.get("prompt_tokens", 0)
        m["output_tokens"] += u.get("completion_tokens", 0)
        m["cost"] += u.get("cost", 0.0) or 0.0
        msg = data["choices"][0]["message"]
        messages.append({k: v for k, v in msg.items() if v is not None and k != "refusal"})
        calls = msg.get("tool_calls") or []
        if not calls:
            break
        for c in calls:
            m["tool_calls"] += 1
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            out = box.run(name, args)[:MAX_TOOL_CHARS]
            m["tool_chars_raw"] += len(out)
            if postprocess is not None and name != "write_file":
                t0 = time.perf_counter()
                out = postprocess(name, args, out)
                m["postprocess_s"] += time.perf_counter() - t0
            m["tool_chars_sent"] += len(out)
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": out})
    m["transcript"] = messages[1:]
    return m
