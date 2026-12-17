"""Candidate 004: 003 with the self-check of the data sheet replaced by two independent transcriptions
plus one reconcile call.

In 003 the check call sees the sheet it must check and nearly always answers "VERDICT: NO CHANGES",
even when the sheet is wrong (it confirms errors, sometimes inventing text to support them). In 004:
  1. Sheet 1: the 003 data sheet prompt at low temperature.
  2. Sheet 2: the same prompt, a separate call at higher temperature, without seeing sheet 1.
  3. Reconcile: one call sees both sheets, lists every disagreement, resolves each one against the drawings
     and the text, and writes the final sheet. Disagreements between independent readings point to the
     uncertain values, which a single self-check does not find.
The sub-question solving is unchanged from 003. The short-task path (no sub-question ids) is unchanged
from 001/002/003 and serves as the noise floor."""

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
2. VISUAL LAYOUT: for each figure, look only at where things are DRAWN on the page (ignore the numbers for now).
   List the labelled points (supports, numbered points, letters, load points) from the highest drawn to the
   lowest drawn, and then from the leftmost to the rightmost. Say which points are drawn at the same height.
3. DIMENSIONS: every dimension number written on the drawings, with its unit. For each one, follow its two end
   ticks / extension lines and say which point, line or level each END touches (for a vertical dimension:
   the upper end is level with ..., the lower end is level with ...). Say which dimensions form one chain and
   that a chain adds up.
4. POINTS: for each figure, choose an origin (say which point) with x to the right and y upward, and give the
   coordinates (x, y) in m of every labelled point, derived from the dimension ends of section 3.
   The coordinates MUST agree with the drawn order of section 2 (a point drawn higher has a larger y).
   State explicitly the height difference between the supports, and whether each point lies above or below
   each support.
5. LOADS: every load: its value with unit, point load or line load or area load, where it acts
   (from x = .. to x = ..), direction. Include loads defined by formulas or given in the text. For area loads,
   say how the load is shared between parallel members (spacing, how many members carry it).
6. MEMBERS: the elements drawn (cables, bars, arches, pylons, anchors, beams), each with the labelled points it
   connects, and the support types if shown.
7. MATERIALS AND SECTIONS: materials, cross-sections and anything to take from the formula sheet.
8. QUESTIONS: for each sub-question {ids}, one line: what exactly is asked and which figure it refers to.

End with the line "END OF DATA SHEET".
"""

RECONCILE_PROMPT = """Two people transcribed the data of this question (sub-questions {ids}) from the task pages
INDEPENDENTLY, without seeing each other's work. Other solvers will rely on one final data sheet. Your job is to
compare the two sheets and produce that final sheet. Do NOT solve the question.

SHEET 1:
{sheet1}
END OF SHEET 1

SHEET 2:
{sheet2}
END OF SHEET 2

Step 1. Write "DIFFERENCES:" and list every point where the two sheets disagree or where only one of them gives
a value: drawn order of points, which level/point each dimension end touches, coordinates, height differences,
load values, where loads act, how area loads are shared between parallel members, members and supports,
what each sub-question asks. Ignore pure wording differences.
For each difference, look again at the drawing and the text of the task pages yourself and decide which is right
(or that both are wrong and what is right), with the reason in one short line. Do not simply prefer one sheet:
neither sheet is more reliable than the other. If there are no differences, write "none".

Step 2. Write the line "FINAL DATA SHEET:" followed by the complete final data sheet (all sections 1 to 8, same
format as the sheets above, with every difference resolved as decided in step 1, and the values both sheets agree
on kept), then the line "END OF DATA SHEET".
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
    m = re.search(r"END OF (THE )?DATA SHEET", sheet, re.I)
    if m:
        sheet = sheet[:m.start()]
    sheet = sheet.strip()
    if len(sheet) > 9000:
        sheet = sheet[:9000] + "\n(...)"
    return sheet


def reconcile(ctx, sheet1, sheet2, ids, images):
    """One reconcile call. Returns the final sheet (falls back to sheet 1 plus the resolved differences)."""
    resp = safe_chat(ctx, HEADER + RECONCILE_PROMPT.format(ids=ids, sheet1=sheet1, sheet2=sheet2),
                     images, temperature=0.1)
    if not resp:
        return sheet1
    m = list(re.finditer(r"FINAL DATA SHEET:?", resp, re.I))
    if m:
        last = m[-1]
        new = clean_sheet(resp[last.end():])
        if (len(new) >= 0.6 * min(len(sheet1), len(sheet2))
                and re.search(r"END OF (THE )?DATA SHEET", resp[last.end():], re.I)):
            return new
    # No usable full sheet: keep sheet 1 and append the resolved differences so the solvers see them.
    d = re.search(r"DIFFERENCES:?", resp, re.I)
    if d:
        end = m[-1].start() if m and m[-1].start() > d.end() else len(resp)
        diffs = resp[d.end():end].strip()
        if diffs and not re.match(r"^\W*none\b", diffs, re.I):
            return (sheet1 + "\n\nDIFFERENCES FOUND BETWEEN TWO INDEPENDENT READINGS, AND THEIR RESOLUTION "
                    "(these override the values above):\n" + diffs[:2500])
    return sheet1


def answer(ctx) -> str:
    images = list(ctx.context_images) + list(ctx.task_images) + list(ctx.formula_images)
    subs = find_subquestions(ctx.task_text)

    if not subs:  # unchanged from 001/002/003
        prompt = HEADER + "Answer the task on the task pages.\n" + RULES.format(words=700, tag="")
        out = solve(ctx, prompt, images, "", "", reserve=0)
        if out.strip():
            return out
        return safe_chat(ctx, HEADER + "Answer the task on the task pages.", images) or "No answer."

    all_ids = ", ".join(subs)
    groups = group_ids(subs, 7)  # same grouping as 001/002/003
    sheet_prompt = HEADER + SHEET_PROMPT.format(ids=all_ids)

    # Two independent transcriptions, then one reconcile call, if the budget still allows one call per group.
    sheet = clean_sheet(safe_chat(ctx, sheet_prompt, images, temperature=0.1))
    if sheet and ctx.calls_left >= len(groups) + 2:
        sheet2 = clean_sheet(safe_chat(ctx, sheet_prompt, images, temperature=0.7))
        if sheet2 and ctx.calls_left >= len(groups) + 1:
            try:
                sheet = reconcile(ctx, sheet, sheet2, all_ids, images)
            except Exception:
                pass
    elif not sheet and ctx.calls_left > len(groups):
        sheet = clean_sheet(safe_chat(ctx, sheet_prompt, images, temperature=0.4))

    sheet_block = ""
    if sheet:
        sheet_block = ("\nDATA SHEET (transcribed twice independently from the task pages and reconciled; "
                       "all sub-questions use it):\n" + sheet + "\nEND OF DATA SHEET\n")
    rules = RULES_SHEET if sheet else RULES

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
