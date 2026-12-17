"""Candidate 001: ground the model in the extracted task text, task pages first, retry degenerate output.

Parent: 000 (one call, images only, introduction page first, no task text in the prompt).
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

TEXT_ONLY_NOTE = (
    "\n(No images are attached to this request: work from the task text alone and from your knowledge of "
    "structural design; make reasonable assumptions about the figures and state them.)\n"
)

_FOREIGN = re.compile(
    "[Ѐ-ӿ؀-ۿऀ-෿぀-ヿ一-鿿가-힯]"
)
_REFUSAL = re.compile(
    r"(please (provide|upload)|you have (not|only) (provided|uploaded)|"
    r"have not provided|no (actual|specific) (task|question)s? (is|are|was|were)? ?provided|"
    r"since you have not provided)",
    re.IGNORECASE,
)


def _badness(text):
    """0 = looks like a real answer; higher = more degenerate."""
    if not text or not text.strip():
        return 100
    t = text.strip()
    score = 0
    if len(t) < 80:
        score += 50
    if _REFUSAL.search(t):
        score += 40
    foreign = len(_FOREIGN.findall(t))
    if foreign > 20 or foreign > 0.03 * len(t):
        score += 40
    # one character repeated many times (e.g. "//////", "ييييي"); markdown rules are short
    if re.search(r"([^\s\-=_*#|.])\1{30,}", t):
        score += 40
    # a short unit repeated many times (e.g. "C.C.C.C.", "(2)\n(2)\n")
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


def answer(ctx) -> str:
    task_imgs = list(ctx.task_images or [])
    ctx_imgs = list(ctx.context_images or [])
    formula_imgs = list(ctx.formula_images or [])

    # Attempts, from richest to leanest input. Task pages always come first:
    # in 000 the model often treated the first image as the only one.
    attempts = [
        (task_imgs, ctx_imgs, formula_imgs, 0.2, False),
        (task_imgs, [], [], 0.4, False),
        ([], [], [], 0.4, True),
    ]

    results = []
    for t_imgs, c_imgs, f_imgs, temp, text_only in attempts:
        if ctx.calls_left <= 0:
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
    # all attempts look degenerate: return the least bad, with any trailing loop cut off
    results.sort(key=lambda r: r[0])
    return _cut_loop(results[0][1])
