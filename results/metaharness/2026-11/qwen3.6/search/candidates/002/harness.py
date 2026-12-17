"""Candidate 002: 001 plus one shared "data sheet" call for multi-part questions.

Before the sub-question calls, one call transcribes the drawings once: every dimension with the two
points/levels it spans, coordinates of every labelled point, loads, members, and what each sub-question
asks. Every sub-question call then gets this data sheet, so all sub-questions work from the same
geometry instead of re-reading the drawing differently each time. The short-task path (no
sub-question ids) is unchanged from 001 and serves as the noise floor."""

import re
from collections import Counter

HEADER = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
The images are, in this order: the introduction page of the exam if there is one, the page or pages of the task,
then the formula sheet and tables you are allowed to use.
Answer in the language of the task.
"""

RULES = """Rules for your answer:
- First list the given numbers and geometry you read from the drawings (spans, heights, loads, scales) in one short block.
- Use simple equilibrium as taught in this course: form diagram (Lageplan) and force diagram (Kraefteplan),
  global moment equilibrium, method of joints or sections, similar triangles, the formula sheet.
  Do NOT set up long symbolic derivations or general equations of curves.
- Be short: at most about {words} words. Never restart the derivation. If a check fails, fix that one step once and move on;
  if still unsure, give your best estimate and continue.
- Where a drawing is asked for, describe it precisely in words: every force, its direction,
  tension (red) or compression (blue), and its magnitude. Give every number with its unit.
- End with a line starting with "FINAL ANSWER{tag}:" followed by the results (numbers with units, short statements).
"""

RULES_SHEET = """Rules for your answer:
- Use the geometry and loads of the DATA SHEET above (coordinates, height differences, which member joins which
  points). Do not re-read the drawing differently. Only if a value is clearly impossible, look again at the
  drawing, say which value you correct and why, in one line.
- Use simple equilibrium as taught in this course: form diagram (Lageplan) and force diagram (Kraefteplan),
  global moment equilibrium, method of joints or sections, similar triangles, the formula sheet.
  Do NOT set up long symbolic derivations or general equations of curves.
- Be short: at most about {words} words. Never restart the derivation. If a check fails, fix that one step once and move on;
  if still unsure, give your best estimate and continue.
- Where a drawing is asked for, describe it precisely in words: every force, its direction,
  tension (red) or compression (blue), and its magnitude. Give every number with its unit.
- End with a line starting with "FINAL ANSWER{tag}:" followed by the results (numbers with units, short statements).
"""

SHEET_PROMPT = """Do NOT solve anything yet. Your job is only to transcribe the data of this question from the
task pages (text and drawings) into a DATA SHEET that other solvers will use. Be exact and complete, be concise.
The question has the sub-questions {ids}.

Write these sections:
1. FIGURES: for each figure (Fig. x.y), one line saying what it shows.
2. DIMENSIONS: every dimension number written on the drawings, with its unit, and exactly between which two
   points, lines or levels it is measured (horizontal or vertical). Dimension chains add up; say so.
3. POINTS: for each figure, choose an origin (say which point) with x to the right and y upward, and give the
   coordinates (x, y) in m of every labelled point (supports, numbered points, letters). Derive them from the
   dimension chains. State explicitly the height difference between the supports, and whether each point lies
   above or below each support.
4. LOADS: every load: its value with unit, point load or line load, where it acts (from x = .. to x = ..),
   direction. Include loads defined by formulas or given in the text.
5. MEMBERS: the elements drawn (cables, bars, arches, pylons, anchors, beams), each with the labelled points it
   connects, and the support types if shown.
6. MATERIALS AND SECTIONS: materials, cross-sections and anything to take from the formula sheet.
7. QUESTIONS: for each sub-question {ids}, one line: what exactly is asked and which figure it refers to.

End with the line "END OF DATA SHEET".
"""

RESCUE = """Below is a draft answer{what} that ran too long and was cut off before it finished.
Using the task pages and the useful parts of the draft, write the finished answer now, briefly
(at most about 300 words): the key steps and numbers, then a line starting with "FINAL ANSWER{tag}:"
with the results (numbers with units, short statements). Do not restart a long derivation.
{sheet}
DRAFT:
{draft}
"""

UNIT_RE = re.compile(r"^(m|cm|mm|kN|N|MN|kNm|m2|m²|m3|%|°|t)(\b|$|/)")


def find_subquestions(text):
    """Return sorted sub-question ids like '1.1', '1.2' found at line starts of the task text."""
    found = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*(\d{1,2})\.(\d{1,2})(?:\s+(.*))?$", line)
        if not m:
            continue
        rest = (m.group(3) or "").strip()
        if rest and (UNIT_RE.match(rest) or not re.match(r"^[A-Za-zÄÖÜäöü(]", rest)):
            continue
        minor_txt = m.group(2)
        if minor_txt.startswith("0"):
            continue  # e.g. "40.00", "4.05": a dimension, not a sub-question
        if len(minor_txt) == 2 and (not rest or int(minor_txt) > 19):
            continue  # e.g. "1.73" alone on a line: a dimension
        found.append((int(m.group(1)), int(minor_txt)))
    if not found:
        return []
    major = Counter(a for a, _ in found).most_common(1)[0][0]
    minors = sorted({b for a, b in found if a == major})
    kept = []
    for b in minors:  # keep a near-contiguous run starting low
        if (not kept and b <= 2) or (kept and b <= kept[-1] + 2):
            kept.append(b)
        elif kept:
            break
    if len(kept) < 2:
        return []
    return ["%d.%d" % (major, b) for b in kept]


def has_final(resp):
    return bool(re.search(r"FINAL\s+ANSWER", resp or "", re.I))


def final_part(resp, limit=700):
    parts = re.split(r"FINAL\s+ANSWER[^:\n]*:?", resp or "", flags=re.I)
    tail = parts[-1].strip() if len(parts) > 1 else (resp or "").strip()[-limit:]
    return tail[:limit]


def safe_chat(ctx, text, images, temperature=0.2):
    try:
        return ctx.chat(text, images=images, temperature=temperature)
    except Exception:
        return ""


def solve(ctx, prompt, images, tag, what, reserve, sheet_block=""):
    """One bounded call; if it never reaches FINAL ANSWER, one rescue call (if budget allows)."""
    resp = safe_chat(ctx, prompt, images)
    if resp and has_final(resp):
        return resp
    if ctx.calls_left > reserve and resp:
        draft = resp[-12000:]
        rescue = safe_chat(ctx, HEADER + RESCUE.format(what=what, tag=tag, draft=draft,
                                                       sheet=sheet_block), images)
        if rescue.strip():
            return rescue
    return resp


def group_ids(ids, max_groups):
    if len(ids) <= max_groups:
        return [[i] for i in ids]
    size = -(-len(ids) // max_groups)
    return [ids[k:k + size] for k in range(0, len(ids), size)]


def clean_sheet(sheet):
    """Keep the data sheet up to its end marker, and bound its length."""
    if not sheet:
        return ""
    m = re.search(r"END OF DATA SHEET", sheet)
    if m:
        sheet = sheet[:m.start()]
    sheet = sheet.strip()
    if len(sheet) > 9000:
        sheet = sheet[:9000] + "\n(...)"
    return sheet


def answer(ctx) -> str:
    images = list(ctx.context_images) + list(ctx.task_images) + list(ctx.formula_images)
    subs = find_subquestions(ctx.task_text)

    if not subs:  # unchanged from 001
        prompt = HEADER + "Answer the task on the task pages.\n" + RULES.format(words=700, tag="")
        out = solve(ctx, prompt, images, "", "", reserve=0)
        if out.strip():
            return out
        return safe_chat(ctx, HEADER + "Answer the task on the task pages.", images) or "No answer."

    all_ids = ", ".join(subs)

    # Shared data sheet: one transcription of the drawings for all sub-questions.
    sheet = clean_sheet(safe_chat(ctx, HEADER + SHEET_PROMPT.format(ids=all_ids), images,
                                  temperature=0.1))
    sheet_block = ""
    if sheet:
        sheet_block = ("\nDATA SHEET (transcribed once from the task pages; all sub-questions use it):\n"
                       + sheet + "\nEND OF DATA SHEET\n")
    rules = RULES_SHEET if sheet else RULES

    groups = group_ids(subs, 7)  # same grouping as 001 (1 sheet + up to 7 calls, rest for rescues)
    sections = []
    known = []
    for gi, group in enumerate(groups):
        label = ", ".join(group)
        tag = " " + label
        remaining = len(groups) - gi - 1
        prev = ""
        if known:
            prev = ("Results already found for earlier sub-questions (use them, do not recompute them):\n"
                    + "\n".join(known) + "\n")
        prompt = (HEADER
                  + sheet_block
                  + "This question has the sub-questions %s. They are answered one at a time.\n" % all_ids
                  + "Now answer ONLY sub-question %s. Do not answer the other sub-questions.\n" % label
                  + prev
                  + rules.format(words=450 * len(group), tag=tag))
        if ctx.calls_left <= 0:
            break
        out = solve(ctx, prompt, images, tag, " to sub-question " + label, reserve=remaining,
                    sheet_block=sheet_block)
        if not out.strip():
            out = "(no answer)"
        sections.append("### %s\n%s" % (label, out.strip()))
        known.append("%s: %s" % (label, final_part(out)))

    result = "\n\n".join(sections)
    if not result.strip():
        result = safe_chat(ctx, HEADER + "Answer the task on the task pages.", images) or "No answer."
    return result
