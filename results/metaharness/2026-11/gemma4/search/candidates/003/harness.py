"""Candidate 003: best-of-N independent whole-task samples, cleaned, then a heuristic pick.

Parent: 001 (task text in the prompt, task pages first, one whole-task call, sequential retries
with fewer images if the answer looks degenerate).

Change: the prompt is 001's, unchanged. Instead of one call plus up to two sequential retries,
the harness draws 4 independent samples in parallel (two with the formula sheet attached, two
without), cleans each one (foreign-script characters removed, junk lines at the start dropped,
trailing repetition loop cut), rejects degenerate ones, and returns the clean sample that covers
the most numbered sub-questions. Only if all 4 are degenerate does it draw 3 more.
"""

import re
from concurrent.futures import ThreadPoolExecutor

PROMPT = """You are a student sitting the written ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
You must now answer ONE task of this exam: "{title}" (weight: about {minutes} minutes of a 180-minute exam).

The attached images are, in this order:
{image_list}

Below is the text extracted from the task pages. It is the authoritative wording of the task: read it carefully,
it contains every question you must answer. The text is bilingual (German and English); the two versions say the
same thing. Labels, numbers and dimensions written inside the figures appear scattered at the end of each page's
text; match them with the drawings in the images.
{context_block}
===== TASK TEXT =====
{task_text}
===== END OF TASK TEXT =====

How to answer:
- Answer in English. Go through the task's questions and sub-questions in order (1.1, 1.2, a), b), ... or the
  bullet points) and answer EVERY one under its own heading with its number. Do not skip any.
- Answer exactly what is asked, using the given geometry, loads and numbers. Do not write a general essay
  about the structure, and do not ask for more information: everything you need is given.
- For calculations: state the formula, insert the numbers, give the result with its unit.
- Where the task asks you to draw or sketch (thrust line, force polygon, funicular shape, moment diagram,
  support reactions, cables, ...), describe the drawing precisely in words: its shape, where it passes,
  every force with its direction, its colour or line style if one is asked for, and its relative or
  approximate magnitude. Compare cases (larger / smaller / equal) when the task asks for it.
- Where the task asks for a choice or a qualitative judgement, state the choice clearly first, then justify
  it in one or two sentences.
- Be concise. End when every sub-question is answered.
"""

TEXT_ONLY_NOTE = (
    "\n(No images are attached to this request: work from the task text alone and from your knowledge of "
    "structural design; make reasonable assumptions about the figures and state them.)\n"
)

_FOREIGN = re.compile(
    "[Ѐ-ӿ؀-ۿऀ-෿぀-ヿ一-鿿가-힯"
    "฀-๿ሀ-፿ក-៿�]"
)
_REFUSAL = re.compile(
    r"(please (provide|upload)|you have (not|only) (provided|uploaded)|"
    r"have not provided|no (actual|specific) (task|question)s? (is|are|was|were)? ?provided|"
    r"since you have not provided|i am ready\.)",
    re.IGNORECASE,
)
_SUBQ = re.compile(
    r"^[ \t]*(\d{1,2})\.(\d{1,2})(?=\t|[ \t]*$|[ \t]+[A-Za-zÄÖÜäöü]{2,})",
    re.MULTILINE,
)


# ---------------------------------------------------------------- prompt


def _image_list(n_task, n_ctx, n_formula):
    parts = []
    if n_task:
        parts.append(f"- {n_task} page(s) of THIS task (questions and figures)")
    if n_ctx:
        parts.append(f"- {n_ctx} introduction page(s) of the exam (project description shared by all tasks)")
    if n_formula:
        parts.append(f"- {n_formula} page(s) of the formula sheet and tables you are allowed to use")
    if not parts:
        return "- (none)"
    return "\n".join(parts)


def _build_prompt(ctx, task_imgs, ctx_imgs, formula_imgs, text_only=False):
    task_text = (ctx.task_text or "").strip() or "(no text could be extracted; read the task pages in the images)"
    context_text = (ctx.context_text or "").strip()
    if context_text:
        context_block = (
            "\n===== INTRODUCTION OF THE EXAM (shared by all tasks) =====\n"
            + context_text
            + "\n===== END OF INTRODUCTION =====\n"
        )
    else:
        context_block = ""
    prompt = PROMPT.format(
        title=ctx.task_title or "",
        minutes=ctx.minutes if ctx.minutes is not None else "?",
        image_list=_image_list(len(task_imgs), len(ctx_imgs), len(formula_imgs)),
        context_block=context_block,
        task_text=task_text,
    )
    if text_only:
        prompt += TEXT_ONLY_NOTE
    return prompt


# ---------------------------------------------------------------- cleaning and checks


def _find_subquestions(text):
    """Numbered sub-questions like 3.1, 3.2, ... (one major number, contiguous minors from 1)."""
    by_major = {}
    for m in _SUBQ.finditer(text or ""):
        major, minor = int(m.group(1)), int(m.group(2))
        if 1 <= minor <= 20:
            by_major.setdefault(major, set()).add(minor)
    best = []
    for major, minors in by_major.items():
        seq = []
        prev = 0
        for mi in sorted(minors):
            if mi > prev + 2:
                break
            seq.append(mi)
            prev = mi
        if seq and seq[0] == 1 and len(seq) > len(best):
            best = [f"{major}.{mi}" for mi in seq]
    return best if len(best) >= 2 else []


def _cut_loop(text):
    """Cut a repetition loop (and everything after it) if enough text comes before it."""
    m = re.search(r"(.{2,40}?)\1{8,}", text, re.DOTALL)
    if m and m.start() > 200:
        return text[: m.start()].rstrip() + "\n", True
    m = re.search(r"(\b\S{2,20})(?:\s+\1\b){8,}", text)
    if m and m.start() > 200:
        return text[: m.start()].rstrip() + "\n", True
    return text, False


def _wordy(line):
    return len(re.findall(r"[A-Za-zÄÖÜäöüß]{2,}", line)) >= 3


def _strip_leading_junk(text):
    """Drop short junk lines at the very start ("C.", "Sleeve", "CC") before the real answer."""
    lines = text.split("\n")
    dropped = 0
    chars = 0
    i = 0
    while i < len(lines) and dropped < 20:
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue
        if _wordy(ln) or re.match(r"^(#{1,4}\s|\*\*|\d{1,2}\.\d{1,2}\b|[a-e]\)\s)", ln):
            break
        if len(ln) > 40:
            break
        chars += len(ln)
        dropped += 1
        i += 1
    if dropped and chars < 300 and i < len(lines):
        return "\n".join(lines[i:])
    return text


def _clean(text):
    """Return (cleaned text, loop_was_cut)."""
    t = text or ""
    t = _FOREIGN.sub("", t)
    t = _strip_leading_junk(t)
    t, cut = _cut_loop(t)
    return t.strip(), cut


def _badness(text, min_len):
    """0 = looks like a real answer; higher = more degenerate."""
    if not text or not text.strip():
        return 100
    t = text.strip()
    score = 0
    if len(t) < min_len:
        score += 50
    if _REFUSAL.search(t[:600]):
        score += 40
    if re.search(r"([^\s\-=_*#|.])\1{30,}", t):
        score += 40
    if re.search(r"(.{2,16}?)\1{12,}", t, re.DOTALL):
        score += 40
    if re.search(r"(\b\S{2,20})(?:\s+\1\b){8,}", t):
        score += 40
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 25 and len(set(lines)) / len(lines) < 0.4:
        score += 30
    words = re.findall(r"[A-Za-zÄÖÜäöüß]{2,}", t)
    if len(t) > 200 and len(" ".join(words)) < 0.35 * len(t):
        score += 30   # mostly symbols, not prose or calculations
    return score


def _coverage(text, ids):
    if not ids:
        return 0
    n = 0
    for sid in ids:
        if re.search(r"(?<![\d.])" + re.escape(sid) + r"(?![\d])", text):
            n += 1
    return n


def _rank_key(cand, ids):
    bad, cut, text = cand["bad"], cand["cut"], cand["text"]
    return (
        bad == 0,
        _coverage(text, ids),
        not cut,
        -bad,
        min(len(text), 6000),
    )


# ---------------------------------------------------------------- main


def _calls_left(ctx):
    try:
        return int(ctx.calls_left)
    except Exception:
        return 0


def _run(ctx, specs, min_len):
    """Run the specs (task_imgs, ctx_imgs, formula_imgs, temperature, text_only) in parallel."""
    n = min(len(specs), _calls_left(ctx))
    specs = specs[:n]
    if not specs:
        return []

    def one(spec):
        t_imgs, c_imgs, f_imgs, temp, text_only = spec
        prompt = _build_prompt(ctx, t_imgs, c_imgs, f_imgs, text_only=text_only)
        try:
            out = ctx.chat(prompt, images=t_imgs + c_imgs + f_imgs, temperature=temp)
        except Exception:
            return None
        if not isinstance(out, str):
            return None
        text, cut = _clean(out)
        return {"text": text, "cut": cut, "bad": _badness(text, min_len), "raw": out}

    results = []
    try:
        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            for r in pool.map(one, specs):
                if r is not None:
                    results.append(r)
    except Exception:
        # fall back to sequential calls if threads are not usable
        for spec in specs:
            if _calls_left(ctx) <= 0:
                break
            r = one(spec)
            if r is not None:
                results.append(r)
    return results


def answer(ctx) -> str:
    task_imgs = list(ctx.task_images or [])
    ctx_imgs = list(ctx.context_images or [])
    formula_imgs = list(ctx.formula_images or [])

    try:
        ids = _find_subquestions(ctx.task_text or "")
    except Exception:
        ids = []
    min_len = 400 if ids else 150

    round1 = [
        (task_imgs, ctx_imgs, formula_imgs, 0.2, False),   # exactly 001's first call
        (task_imgs, ctx_imgs, formula_imgs, 0.5, False),
        (task_imgs, ctx_imgs, [], 0.3, False),
        (task_imgs, [], [], 0.5, False),
    ]
    cands = _run(ctx, round1, min_len)

    if not any(c["bad"] == 0 for c in cands):
        round2 = [
            (task_imgs, [], [], 0.3, False),
            ([], [], [], 0.3, True),
            ([], [], [], 0.6, True),
        ]
        cands += _run(ctx, round2, min_len)

    if not cands:
        return "No answer could be produced."
    cands.sort(key=lambda c: _rank_key(c, ids), reverse=True)
    best = cands[0]["text"]
    return best if best.strip() else (cands[0]["raw"] or "No answer could be produced.")
