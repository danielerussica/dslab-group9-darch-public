"""A harness candidate: one Python file with answer(ctx) -> str, checked before it runs.

The check is a guard against honest mistakes and casual reward hacking (reading the key from
disk), not a sandbox. Read every candidate before you trust its score.
"""
import ast
import importlib.util
from pathlib import Path

from baseline import models

ALLOWED_IMPORTS = frozenset({
    "__future__", "re", "json", "math", "statistics", "collections", "itertools", "functools",
    "textwrap", "string", "dataclasses", "typing", "concurrent",
})
BANNED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "breakpoint",
})
SAFE_DUNDERS = frozenset({"__name__", "__doc__"})  # type(exc).__name__ is fine
MAX_CALLS = 10
DEFAULT_MAX_TOKENS = 4000


def _import_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [node.module or "" if node.level == 0 else "."]
    return []


def check_source(source: str) -> list[str]:
    """Problems that stop a candidate from running: syntax, imports, banned names, no answer()."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    problems = []
    for node in ast.walk(tree):
        problems += [f"import not allowed: {n}" for n in _import_names(node)
                     if n.split(".")[0] not in ALLOWED_IMPORTS]
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"name not allowed: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in SAFE_DUNDERS:
            problems.append(f"dunder attribute not allowed: {node.attr}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "answer" for n in tree.body):
        problems.append("no top-level answer(ctx) function")
    return problems


def load(path: Path):
    """Import a checked harness.py as a module."""
    spec = importlib.util.spec_from_file_location(f"candidate_{Path(path).parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(items_dir: Path, name: str | None) -> str:
    path = items_dir / name if name else None
    return path.read_text() if path and path.is_file() else ""


class BudgetExceeded(RuntimeError):
    """The harness asked for more model calls than one task allows."""


class Context:
    """What a harness sees for one task. ctx.chat is its only way to reach the model."""

    def __init__(self, chat, model: str, items_dir: Path, task: dict, exam: dict,
                 max_calls: int = MAX_CALLS):
        items_dir = Path(items_dir)
        self._chat = chat
        self._model = model
        self.task_title = task["title"]
        self.minutes = task["minutes"]
        self.task_images = [items_dir / name for name in task.get("images") or [task["image"]]]
        self.task_image = self.task_images[0]
        self.task_text = _read(items_dir, task.get("text"))
        self.worksheet_images = [items_dir / name for name in task.get("worksheet_images", [])]
        self.context_images = [items_dir / name for name in exam.get("context_images", [])]
        self.context_text = _read(items_dir, exam.get("context_text"))
        self.formula_images = [items_dir / name for name in exam.get("formula_images", [])]
        self.max_calls = max_calls
        self.calls: list[dict] = []
        self._allowed_images = {*self.task_images, *self.worksheet_images, *self.context_images,
                                *self.formula_images}

    @property
    def calls_left(self) -> int:
        return self.max_calls - len(self.calls)

    def chat(self, text: str, images=(), temperature: float = 0.2,
             max_tokens: int | None = None) -> str:
        """One call to the student model. Images must come from this task's ctx image lists."""
        if self.calls_left <= 0:
            raise BudgetExceeded(f"more than {self.max_calls} calls for one task")
        images = [Path(p) for p in images]
        foreign = [p for p in images if p not in self._allowed_images]
        if foreign:
            raise ValueError(f"image not part of this task: {foreign[0]}")
        extra = dict(models.OPTIONS.get(self._model, {}))
        server_cap = extra.pop("max_tokens", DEFAULT_MAX_TOKENS)
        max_tokens = max_tokens or server_cap
        base = {"text": text, "images": [p.name for p in images],
                "temperature": temperature, "max_tokens": max_tokens}
        try:
            reply = self._chat(models.MODELS[self._model], text, images, temperature=temperature,
                               max_tokens=max_tokens, extra=extra)
        except Exception as exc:
            self.calls.append({**base, "response": None, "error": f"{type(exc).__name__}: {exc}"})
            raise
        self.calls.append({**base, "response": reply["text"], "error": None,
                           **{k: reply.get(k) for k in
                              ("finish_reason", "tokens_in", "tokens_out", "duration_s")}})
        return reply["text"]
