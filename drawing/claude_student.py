"""Claude as a drawer: one `claude -p` call per prompt.

The drawer gets no solutions: it reads only the images it is given (the task or worksheet pages with
its drawing) with the Read tool, runs in an empty folder outside the repo, and gets no API keys.
Every call holds a slot of the shared Claude gate; a usage-limit reply waits and retries.
"""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from metaharness import claude_gate

REPO = Path(__file__).resolve().parent.parent
CLAUDE_DRAWERS = {"claude-sonnet": "claude-sonnet-5-5", "claude-opus": "claude-opus-5-5"}
BLOCKED_TOOLS = "Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch,Glob,Grep,Task,Agent"
SECRET_ENV_PREFIXES = ("SWISSAI_", "LITELLM_")
TIMEOUT_S = 900


def _prompt(text: str, image_paths: list[Path]) -> str:
    if not image_paths:
        return text
    files = "\n".join(str(Path(p).resolve()) for p in image_paths)
    return (text + "\n\nThe attached images are these files. Open each one with the Read tool before you "
            "answer, then reply as asked above:\n" + files)


def claude_chat(model_id: str, text: str, image_paths: list[Path], max_tokens: int = 8000,
                run=subprocess.run, sleep=time.sleep) -> dict:
    """Run one drawer prompt through claude -p; same reply keys as baseline.models.chat."""
    dirs = sorted({str(Path(p).resolve().parent) for p in image_paths})
    cmd = ["claude", "-p", _prompt(text, image_paths), "--restricted", "--allowedTools", "Read",
           "--disallowedTools", BLOCKED_TOOLS, "--output-format", "json", "--model", model_id,
           "--no-session-persistence"]
    for d in dirs:
        cmd += ["--add-dir", d]
    env = {k: v for k, v in os.environ.items() if not k.startswith(SECRET_ENV_PREFIXES)}
    env["CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS"] = "1"
    while True:
        with claude_gate.slot(), tempfile.TemporaryDirectory(prefix="claude-student-") as cwd:
            proc = run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, env=env, cwd=cwd,
                       stdin=subprocess.DEVNULL)  # no stdin: a background run would stop (SIGTTIN)
        if not claude_gate.limit_reply(proc.stdout, proc.stderr, proc.returncode):
            break
        sleep(claude_gate.limit_wait_s())
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude drawer: no JSON reply (exit {proc.returncode})") from None
    if out.get("is_error"):
        raise RuntimeError(f"claude drawer: error reply (subtype {out.get('subtype', '?')})")
    usage = out.get("usage") or {}
    return {"text": out.get("result") or "", "finish_reason": "stop",
            "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens"),
            "duration_s": round((out.get("duration_ms") or 0) / 1000, 1)}
