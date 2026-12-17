import base64
from pathlib import Path

import pytest

from baseline import models


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def ok_payload(text="hello"):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(models, "load_env", lambda: ("https://example.test/v1", "k"))


def test_chat_builds_text_and_image_parts(env, monkeypatch, tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"PNGDATA")
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return FakeResponse(200, ok_payload("answer"))

    monkeypatch.setattr(models.requests, "post", fake_post)
    out = models.chat("m/x", "question?", [img])
    assert sent["url"] == "https://example.test/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer k"
    parts = sent["body"]["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "question?"}
    assert parts[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(b"PNGDATA").decode()
    assert out["text"] == "answer"
    assert out["tokens_in"] == 10 and out["tokens_out"] == 3
    assert out["duration_s"] >= 0


def test_chat_retries_on_429_with_server_hint_then_raises(env, monkeypatch):
    calls = []
    monkeypatch.setattr(models, "MAX_ATTEMPTS", 4)
    monkeypatch.setattr(models, "JITTER_S", 0)
    monkeypatch.setattr(models.time, "sleep", lambda s: calls.append(("sleep", s)))
    bodies = iter([{"error": {"message": "Rate limit. Retry after 44 seconds."}},
                   {"error": "slow down"}, {"error": "slow down"}, {"error": "slow down"}])

    def fake_post(url, headers, json, timeout):
        calls.append("post")
        return FakeResponse(429, next(bodies))

    monkeypatch.setattr(models.requests, "post", fake_post)
    with pytest.raises(RuntimeError, match="429"):
        models.chat("m/x", "q", [])
    assert calls == ["post", ("sleep", 46), "post", ("sleep", 10), "post", ("sleep", 10), "post"]


def test_chat_raises_on_other_http_error(env, monkeypatch):
    monkeypatch.setattr(models.requests, "post",
                        lambda url, headers, json, timeout: FakeResponse(400, {"error": "bad"}))
    with pytest.raises(RuntimeError, match="400"):
        models.chat("m/x", "q", [])


def test_load_env_fails_without_key(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("SWISSAI_API_KEY", raising=False)
    monkeypatch.delenv("SWISSAI_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="SWISSAI_API_KEY"):
        models.load_env()


def test_chat_non_json_error_body_raises_runtime_error(env, monkeypatch):
    class Html(FakeResponse):
        def json(self):
            raise ValueError("not json")
    resp = Html(502, {})
    resp.text = "<html>Bad Gateway</html>"
    monkeypatch.setattr(models.requests, "post", lambda url, headers, json, timeout: resp)
    with pytest.raises(RuntimeError, match="502"):
        models.chat("m/x", "q", [])


def test_chat_raises_when_no_choices(env, monkeypatch):
    monkeypatch.setattr(models.requests, "post",
                        lambda url, headers, json, timeout: FakeResponse(200, {"error": "x"}))
    with pytest.raises(RuntimeError, match="no choices"):
        models.chat("m/x", "q", [])


def test_chat_null_content_becomes_empty_text(env, monkeypatch):
    payload = ok_payload()
    payload["choices"][0]["message"]["content"] = None
    monkeypatch.setattr(models.requests, "post",
                        lambda url, headers, json, timeout: FakeResponse(200, payload))
    assert models.chat("m/x", "q", [])["text"] == ""


def test_chat_returns_finish_reason(env, monkeypatch):
    monkeypatch.setattr(models.requests, "post",
                        lambda url, headers, json, timeout: FakeResponse(200, ok_payload()))
    assert models.chat("m/x", "q", [])["finish_reason"] == "stop"


def test_chat_merges_extra_fields_into_body(env, monkeypatch):
    sent = {}
    monkeypatch.setattr(models.requests, "post",
                        lambda url, headers, json, timeout: sent.update(body=json) or FakeResponse(200, ok_payload()))
    models.chat("m/x", "q", [], extra={"chat_template_kwargs": {"enable_thinking": False}})
    assert sent["body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_chat_retries_connection_errors(env, monkeypatch):
    calls = []
    monkeypatch.setattr(models, "JITTER_S", 0)
    monkeypatch.setattr(models.time, "sleep", lambda s: calls.append(("sleep", s)))
    replies = iter([models.requests.ConnectionError("dns"), FakeResponse(200, {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}})])

    def fake_post(url, headers, json, timeout):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(models.requests, "post", fake_post)
    assert models.chat("m/x", "q", [])["text"] == "ok"
    assert calls == [("sleep", models.RETRY_WAIT_S)]


def sequence_post(monkeypatch, statuses, posts):
    """requests.post that answers with the given HTTP statuses in order and counts the calls."""
    it = iter(statuses)

    def fake_post(url, headers, json, timeout):
        posts.append(1)
        status = next(it)
        return FakeResponse(status, ok_payload() if status == 200 else {"error": f"status {status}"})
    monkeypatch.setattr(models.requests, "post", fake_post)


def test_chat_retries_server_errors_then_succeeds(env, monkeypatch):
    posts, sleeps = [], []
    monkeypatch.setattr(models, "SERVER_ERROR_WAIT_S", 30)
    monkeypatch.setattr(models.time, "sleep", sleeps.append)
    sequence_post(monkeypatch, [500, 200], posts)
    assert models.chat("m/x", "q", [])["text"] == "hello"
    assert len(posts) == 2 and sleeps == [models.SERVER_ERROR_WAIT_S]


def test_chat_gives_up_after_three_server_errors(env, monkeypatch):
    posts = []
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    sequence_post(monkeypatch, [502, 502, 502], posts)
    with pytest.raises(RuntimeError, match="HTTP 502"):
        models.chat("m/x", "q", [])
    assert len(posts) == models.SERVER_ERROR_ATTEMPTS == 3


def test_chat_raises_at_once_on_bad_request(env, monkeypatch):
    posts = []
    sequence_post(monkeypatch, [400], posts)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        models.chat("m/x", "q", [])
    assert len(posts) == 1


def test_qwen38_fp8_short_name():
    assert models.MODELS["qwen3.8fp8"] == "CSCS-Inference/Qwen/Qwen3.8-27B-FP8"
    assert models.OPTIONS["qwen3.8fp8"] == {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 16000}


def test_chat_resends_images_as_jpeg_after_413(env, monkeypatch, tmp_path):
    import pymupdf
    img = tmp_path / "a.png"
    pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False).save(str(img))
    sent = []

    def fake_post(url, headers, json, timeout):
        sent.append(json["messages"][0]["content"][1]["image_url"]["url"][:22])
        return FakeResponse(413, {"error": "Payload Too Large"}) if len(sent) == 1 else FakeResponse(200, ok_payload())

    monkeypatch.setattr(models.requests, "post", fake_post)
    out = models.chat("m/x", "q", [img])
    assert sent == ["data:image/png;base64,", "data:image/jpeg;base64"]
    assert out["image_format"] == "jpeg" and out["text"] == "hello"


def test_chat_raises_when_jpeg_is_still_too_large(env, monkeypatch, tmp_path):
    import pymupdf
    img = tmp_path / "a.png"
    pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False).save(str(img))
    monkeypatch.setattr(models.requests, "post",
                        lambda url, headers, json, timeout: FakeResponse(413, {"error": "too large"}))
    with pytest.raises(RuntimeError, match="413"):
        models.chat("m/x", "q", [img])
