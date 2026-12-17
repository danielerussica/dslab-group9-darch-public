"""Candidate 002: answer long tasks one sub-question group per call, with per-part retries.

Parent: 001 (task text in the prompt, task pages first, whole task in one call, retry whole task if degenerate).
Change: when the task text contains numbered sub-questions (1.1, 1.2, ...), the task is answered in several
calls, each answering only one small group of sub-questions (earlier clean answers are passed along as text).
A degenerate sample (loop, foreign script, refusal) then costs one part, and is retried for that part only,
instead of zeroing the whole long question. Tasks without numbered sub-questions keep 001's exact path.
"""

import re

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

PART_PROMPT = """You are a student sitting the written ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
You are working on the task "{title}" (weight: about {minutes} minutes of a 180-minute exam).
The task has the sub-questions {all_ids}. In THIS step you answer ONLY sub-question(s) {part_ids}.

The attached images are, in this order:
{image_list}

Below is the text extracted from the task pages. It is the authoritative wording of the task. The text is
bilingual (German and English); the two versions say the same thing. Labels, numbers and dimensions written
inside the figures appear scattered at the end of each page's text; match them with the drawings in the images.
{context_block}
===== TASK TEXT =====
{task_text}
===== END OF TASK TEXT =====
{previous_block}
How to answer sub-question(s) {part_ids}:
- Answer in English, only {part_ids}, each under its own heading "### <number>". Do not answer the other
  sub-questions and do not repeat the task text. Start your reply directly with the heading "### {first_id}".
- Answer exactly what is asked, using the given geometry, loads and numbers (and, where needed, the results of
  the earlier sub-questions given above). Do not write a general essay and do not ask for more information.
- For calculations: state the formula, insert the numbers, give the result with its unit.
- Where the sub-question asks you to draw or sketch (thrust line, force polygon, funicular shape, moment
  diagram, support reactions, cables, ...), describe the drawing precisely in words: its shape, where it
  passes, every force with its direction, its colour or line style if one is asked for, and its relative or
  approximate magnitude. Compare cases (larger / smaller / equal) when asked.
- Where it asks for a choice or a qualitative judgement, state the choice clearly first, then justify it in
  one or two sentences.
- Be concise. Stop when {part_ids} is answered.
"""

TEXT_ONLY_NOTE = (
    "\n(No images are attached to this request: work from the task text alone and from your knowledge of "
    "structural design; make reasonable assumptions about the figures and state them.)\n"
)

MAX_PARTS = 5            # at most this many part calls before retries; leaves room for retries
PART_MAX_TOKENS = 3000   # a single part needs far less than the whole task
PREV_CHARS_EACH = 1200
PREV_CHARS_TOTAL = 4000

_FOREIGN = re.compile(
    "[Ѐ-ӿ؀-ۿऀ-෿぀-ヿ一-鿿가-힯]"
)
_REFUSAL = re.compile(
    r"(please (provide|upload)|you have (not|only) (provided|uploaded)|"
    r"have not provided|no (actual|specific) (task|question)s? (is|are|was|were)? ?provided|"
    r"since you have not provided)",
    re.IGNORECASE,
)
# a sub-question number at the start of a line: "4.1<tab>", "3.2 Determine ...", "1.5" alone
_SUBQ = re.compile(
    r"^[ \t]*(\d{1,2})\.(\d{1,2})(?=\t|[ \t]*$|[ \t]+[A-Za-zÄÖÜäöü]{2,})",
    re.MULTILINE,
)


def _badness(text, min_len=80):
    """0 = looks like a real answer; higher = more degenerate."""
    if not text or not text.strip():
        return 100
    t = text.strip()
    score = 0
    if len(t) < min_len:
        score += 50
    if _REFUSAL.search(t):
        score += 40
    foreign = len(_FOREIGN.findall(t))
    if foreign > 20 or foreign > 0.03 * len(t):
        score += 40
    if re.search(r"([^\s\-=_*#|.])\1{30,}", t):
        score += 40
    if re.search(r"(.{2,16}?)\1{12,}", t, re.DOTALL):
        score += 40
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 25:
        uniq = len(set(lines)) / len(lines)
        if uniq < 0.4:
            score += 30
    return score


def _cut_loop(text):
    """Remove a trailing repetition loop so a partly good answer is still readable."""
    m = re.search(r"(.{2,40}?)\1{8,}", text, re.DOTALL)
    if m and m.start() > 200:
        return text[: m.start()].rstrip() + "\n"
    return text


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


def _context_block(ctx):
    context_text = (ctx.context_text or "").strip()
    if not context_text:
        return ""
    return (
        "\n===== INTRODUCTION OF THE EXAM (shared by all tasks) =====\n"
        + context_text
        + "\n===== END OF INTRODUCTION =====\n"
    )


def _task_text(ctx):
    return (ctx.task_text or "").strip() or "(no text could be extracted; read the task pages in the images)"


def _minutes(ctx):
    return ctx.minutes if ctx.minutes is not None else "?"


def _build_prompt(ctx, task_imgs, ctx_imgs, formula_imgs, text_only=False):
    prompt = PROMPT.format(
        title=ctx.task_title or "",
        minutes=_minutes(ctx),
        image_list=_image_list(len(task_imgs), len(ctx_imgs), len(formula_imgs)),
        context_block=_context_block(ctx),
        task_text=_task_text(ctx),
    )
    if text_only:
        prompt += TEXT_ONLY_NOTE
    return prompt


def _previous_block(done):
    """Clean answers to earlier parts, shortened, so later parts can reuse their results."""
    if not done:
        return ""
    chunks = []
    total = 0
    for ids, txt in done:
        t = txt.strip()
        if len(t) > PREV_CHARS_EACH:
            t = t[:PREV_CHARS_EACH].rstrip() + " [...]"
        if total + len(t) > PREV_CHARS_TOTAL:
            break
        chunks.append(t)
        total += len(t)
    if not chunks:
        return ""
    return (
        "\n===== YOUR ANSWERS TO THE EARLIER SUB-QUESTIONS (for reference) =====\n"
        + "\n\n".join(chunks)
        + "\n===== END OF EARLIER ANSWERS =====\n"
    )


def _build_part_prompt(ctx, all_ids, part, done, task_imgs, ctx_imgs, formula_imgs, text_only=False):
    part_ids = ", ".join(part)
    prompt = PART_PROMPT.format(
        title=ctx.task_title or "",
        minutes=_minutes(ctx),
        all_ids=", ".join(all_ids),
        part_ids=part_ids,
        first_id=part[0],
        image_list=_image_list(len(task_imgs), len(ctx_imgs), len(formula_imgs)),
        context_block=_context_block(ctx),
        task_text=_task_text(ctx),
        previous_block=_previous_block(done),
    )
    if text_only:
        prompt += TEXT_ONLY_NOTE
    return prompt


def _find_subquestions(text):
    """Numbered sub-questions like 3.1, 3.2, ... of the task (one major number, contiguous minors from 1)."""
    by_major = {}
    for m in _SUBQ.finditer(text or ""):
        major, minor = int(m.group(1)), int(m.group(2))
        if minor < 1 or minor > 20:
            continue
        by_major.setdefault(major, set()).add(minor)
    best = []
    for major, minors in by_major.items():
        seq = []
        prev = 0
        for mi in sorted(minors):
            if mi > prev + 2:   # a jump means dimensions, not sub-questions
                break
            seq.append(mi)
            prev = mi
        if not seq or seq[0] != 1:
            continue
        if len(seq) > len(best):
            best = [f"{major}.{mi}" for mi in seq]
    return best if len(best) >= 2 else []


def _group(ids, max_parts):
    size = -(-len(ids) // max_parts)
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def _calls_left(ctx):
    try:
        return int(ctx.calls_left)
    except Exception:
        return 0


def _whole_task(ctx, task_imgs, ctx_imgs, formula_imgs):
    """Path of candidate 001, unchanged."""
    attempts = [
        (task_imgs, ctx_imgs, formula_imgs, 0.2, False),
        (task_imgs, [], [], 0.4, False),
        ([], [], [], 0.4, True),
    ]
    results = []
    for t_imgs, c_imgs, f_imgs, temp, text_only in attempts:
        if _calls_left(ctx) <= 0:
            break
        images = t_imgs + c_imgs + f_imgs
        prompt = _build_prompt(ctx, t_imgs, c_imgs, f_imgs, text_only=text_only)
        try:
            out = ctx.chat(prompt, images=images, temperature=temp)
        except Exception:
            continue
        bad = _badness(out)
        results.append((bad, out))
        if bad == 0:
            return out
    if not results:
        return "No answer could be produced."
    results.sort(key=lambda r: r[0])
    return _cut_loop(results[0][1])


def _by_parts(ctx, ids, task_imgs, ctx_imgs, formula_imgs):
    parts = _group(ids, MAX_PARTS)
    attempts = [
        (task_imgs, ctx_imgs, formula_imgs, 0.2, False),
        (task_imgs, ctx_imgs, formula_imgs, 0.4, False),
        (task_imgs, [], [], 0.4, False),
        ([], [], [], 0.4, True),
    ]
    done = []      # (part, clean answer) for the prompt of later parts
    pieces = []    # final answer pieces in order
    for idx, part in enumerate(parts):
        remaining_parts = len(parts) - idx - 1
        results = []
        for k, (t_imgs, c_imgs, f_imgs, temp, text_only) in enumerate(attempts):
            # always keep one call for each remaining part; retries use only the spare calls
            if _calls_left(ctx) - remaining_parts <= 0:
                break
            prompt = _build_part_prompt(ctx, ids, part, done, t_imgs, c_imgs, f_imgs, text_only=text_only)
            try:
                out = ctx.chat(prompt, images=t_imgs + c_imgs + f_imgs, temperature=temp,
                               max_tokens=PART_MAX_TOKENS)
            except Exception:
                continue
            bad = _badness(out, min_len=40)
            results.append((bad, out))
            if bad == 0:
                break
        best = None
        if results:
            results.sort(key=lambda r: r[0])
            bad, out = results[0]
            if bad == 0:
                best = out.strip()
            else:
                cut = _cut_loop(out).strip()
                if _badness(cut, min_len=40) == 0:
                    best = cut
        if best:
            done.append((part, best))
            pieces.append(best)
        else:
            pieces.append("### " + ", ".join(part) + "\n(no answer)")
    return "\n\n".join(pieces)


def answer(ctx) -> str:
    task_imgs = list(ctx.task_images or [])
    ctx_imgs = list(ctx.context_images or [])
    formula_imgs = list(ctx.formula_images or [])

    ids = []
    try:
        ids = _find_subquestions(ctx.task_text or "")
    except Exception:
        ids = []

    if ids and _calls_left(ctx) >= len(_group(ids, MAX_PARTS)) + 1:
        try:
            out = _by_parts(ctx, ids, task_imgs, ctx_imgs, formula_imgs)
            # if every part failed, fall back to the whole-task path with what is left
            if out.count("(no answer)") < len(_group(ids, MAX_PARTS)) or _calls_left(ctx) <= 0:
                return out
        except Exception:
            pass
    return _whole_task(ctx, task_imgs, ctx_imgs, formula_imgs)
