"""The Claude drawer: claude -p with the Read tool only, behind the shared gate, never near data/."""
import json
import subprocess
from pathlib import Path

from drawing import claude_student
from metaharness import claude_gate


class _Proc:
    def __init__(self, out, code=0):
        self.stdout, self.stderr, self.returncode = json.dumps(out), "", code


def _fake_run(replies, seen):
    def run(cmd, **kw):
        seen.append((cmd, kw))
        return replies.pop(0)
    return run


def _gate(tmp_path, monkeypatch):
    monkeypatch.setenv("MH_CLAUDE_GATE_DIR", str(tmp_path / "gate"))


def test_command_reads_only_the_image_folders(tmp_path, monkeypatch):
    _gate(tmp_path, monkeypatch)
    monkeypatch.setenv("SWISSAI_API_KEY", "secret")
    img = tmp_path / "pages" / "grid-0.png"
    img.parent.mkdir()
    img.write_bytes(b"x")
    seen = []
    r = claude_student.claude_chat("claude-sonnet-5-5", "draw this", [img],
                                   run=_fake_run([_Proc({"result": "ok", "usage": {}})], seen))
    cmd, kw = seen[0]
    assert r["text"] == "ok"
    assert "--restricted" in cmd and cmd[cmd.index("--allowedTools") + 1] == "Read"
    assert cmd[cmd.index("--model") + 1] == "claude-sonnet-5-5"
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "--add-dir"] == [str(img.parent.resolve())]
    assert not any("/data" in c for c in cmd)
    assert not any(k.startswith(("SWISSAI_", "LITELLM_")) for k in kw["env"])
    assert not Path(kw["cwd"]).resolve().is_relative_to(claude_student.REPO)
    assert kw["stdin"] is subprocess.DEVNULL
    assert "solution" not in " ".join(cmd).lower()


def test_usage_limit_waits_and_retries(tmp_path, monkeypatch):
    _gate(tmp_path, monkeypatch)
    waits = []
    replies = [_Proc({"is_error": True, "result": "Claude usage limit reached"}, code=1),
               _Proc({"result": "drawn", "usage": {"output_tokens": 5}})]
    r = claude_student.claude_chat("claude-opus-5-5", "draw", [], run=_fake_run(replies, []),
                                   sleep=waits.append)
    assert r["text"] == "drawn" and waits == [claude_gate.limit_wait_s()]
