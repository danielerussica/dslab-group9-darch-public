"""Candidate 008: 005 with a larger output budget on every call (max_tokens 8000 instead of the default 4000).

In 003/005 about 25-30 calls per evaluation hit finish_reason "length" at 4000 tokens:
  - long derivations (truss member forces, funicular constructions) are cut mid-equation; the rescue call then often
    copies the draft it is shown and is cut at the same place (005 2016_summer task 10 runs 1 and 2: the returned
    answer ends inside an equation, no FINAL ANSWER at all; same for task 8 run 1, task 4 run 2);
  - the shared DATA SHEET call of long questions is itself cut (005 2014_summer task 1 run 1, task 3 runs 1 and 3,
    2016_winter task 1 run 3, task 4 run 3 ...), so the later sheet sections (materials, list of sub-questions) are
    missing for every sub-question.
008 changes only the budget: every ctx.chat call asks for max_tokens=8000; if the API rejects that value, the call is
repeated with the default budget, so the harness degrades to exactly 005. Prompts, calls, grouping, rescue logic and
temperatures are identical to 005."""

import re
from collections import Counter

MAX_TOKENS = 8000

HEADER = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
The images are, in this order: the introduction page of the exam if there is one, the page or pages of the task,
then the formula sheet and tables you are allowed to use.
Answer in the language of the task.
"""

HEADER_NOFORM = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
The images are, in this order: the introduction page of the exam if there is one, then the page or pages of the task.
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

STRUCT_RULES = """Rules for the truss (STRUCTURE block above):
- For the nodes, bars, supports and the node where each load acts, use the STRUCTURE block. Where it disagrees with
  the data sheet or with your own first impression, the STRUCTURE block wins.
- Name bars by the node pairs (or the bar numbers of the drawing) of the STRUCTURE block, so every force can be
  located. For member forces, go joint by joint (or use sections) with the bar directions from the node coordinates.
- If a question asks you to CONFIRM a property (for example that the truss is statically determinate), the property
  holds. Show the check ONCE with the counts of the STRUCTURE block (for a plane truss 2k = r + s, with k nodes,
  s bars, r support reactions). Never recount more than once; if the counts do not match, say so in one line,
  state the conclusion and move on.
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

CHECK_PROMPT = """Below is a DATA SHEET that was transcribed from the task pages of this question
(sub-questions {ids}). Other solvers will rely on it, so check it against the drawings and the text.

DATA SHEET TO CHECK:
{sheet}
END OF DATA SHEET

Check these points one by one, each in one or two short lines:
A. For each figure: list the labelled points from the highest DRAWN to the lowest DRAWN on the page (look at the
   picture, not at the numbers). Do the y-coordinates of the sheet have the same order? Same for left-to-right
   and the x-coordinates.
B. For each vertical and each horizontal dimension: which point or level does each end tick touch in the drawing?
   Does the sheet use the dimension between those same two levels/points? Do the chains add up to the totals?
C. Loads: values, units, where they act, and how area loads are shared between parallel members, as in the text.
D. Every sub-question {ids} is listed with what it asks.

Then write exactly one of these two endings:
- If everything agrees: a line "VERDICT: NO CHANGES".
- If something is clearly wrong: a line "VERDICT: CORRECTED", then a short list of the corrections (what was wrong,
  what is right, why), then the line "CORRECTED DATA SHEET:" followed by the complete corrected data sheet
  (all sections, same format) and the line "END OF DATA SHEET".
Only correct what the drawing or text clearly contradicts; keep everything else unchanged.
"""

STRUCT_PROMPT = """Do NOT solve anything. Your only job is to transcribe the BAR STRUCTURE (truss / frame made of
straight bars) drawn on the task pages, so that other solvers can count nodes and bars and find member forces.
Look closely at the drawings (form diagram / Lageplan / elevation). Be exact and concise. If there are several
truss drawings (for example an original and an alternative), do every step for each of them separately.

Write these sections:
1. DIMENSION LINES: dimension chains are often drawn above, below or beside the whole drawing, and their ticks
   continue as thin or dashed extension lines across the drawing. A chain drawn at the top does NOT necessarily
   measure the top chord. For each chain, list its values in order and, for every tick, follow its extension
   line across the drawing and name the node(s) that lie on it (for example: "tick at x = 5.00: passes through the
   lower node under the load arrow"). Do the same for vertical dimensions (which node levels they span).
2. NODES: a node is a point where the ends of straight bars meet (also at supports and where a bar ends at a support).
   Give every node a name (use the numbers or letters written on the drawing; otherwise names like U1, U2 ... for
   lower nodes and O1, O2 ... for upper nodes, numbered from left to right). For each node: coordinates (x, y) in m
   (origin at the left support, x to the right, y upward), taken from the ticks of section 1; whether it is a
   support (pin = 2 reactions, roller = 1 reaction, hinge between parts); and which external load arrow points at
   it (name and value). Every load arrow must end at a node; if one seems to act between nodes, look again.
3. BARS: every straight bar as a numbered line "bar: node - node, horizontal / vertical / diagonal, length in m".
   Use the bar numbers written on the drawing if there are any. Go through the drawing triangle by triangle, from
   left to right, so that no bar is missed or counted twice. Check that at every node at least two bars meet.
4. COUNTS: number of nodes k, bars s, support reactions r, and 2k compared with r + s (one line; count each item
   once, do not recount in a loop).

End with the line "END OF STRUCTURE".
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
TRUSS_RE = re.compile(r"(?i)(truss|fachwerk|stabwerk)")

# Set to False after the first call that rejects MAX_TOKENS, so later calls use the default budget directly.
_BUDGET = {"big_ok": True}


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


def is_truss_task(ctx):
    """True if the task's own text (not the exam introduction) is about a truss."""
    text = (ctx.task_text or "") + "\n" + (ctx.task_title or "")
    return bool(TRUSS_RE.search(text))


def has_final(resp):
    return bool(re.search(r"FINAL\s+ANSWER", resp or "", re.I))


def final_part(resp, limit=700):
    parts = re.split(r"FINAL\s+ANSWER[^:\n]*:?", resp or "", flags=re.I)
    tail = parts[-1].strip() if len(parts) > 1 else (resp or "").strip()[-limit:]
    return tail[:limit]


def safe_chat(ctx, text, images, temperature=0.2):
    """One model call with the larger budget; if that call fails, retry once with the default budget."""
    if _BUDGET["big_ok"]:
        try:
            return ctx.chat(text, images=images, temperature=temperature, max_tokens=MAX_TOKENS)
        except Exception as exc:
            # Stop asking for the larger budget only if the error is about the budget itself.
            if re.search(r"(?i)max_?tokens|token", str(exc)):
                _BUDGET["big_ok"] = False
            if ctx.calls_left <= 0:
                return ""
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


def clean_structure(text):
    """Keep the structure block up to its end marker, and bound its length. Empty if it looks unusable."""
    if not text:
        return ""
    m = re.search(r"END OF STRUCTURE", text)
    if m:
        text = text[:m.start()]
    text = text.strip()
    if len(text) < 80:
        return ""
    if len(text) > 7000:
        text = text[:7000] + "\n(...)"
    return text


def get_structure(ctx, ctx_task_images):
    """One focused call that transcribes nodes and bars of the truss drawings. Returns a block or ''."""
    try:
        resp = safe_chat(ctx, HEADER_NOFORM + STRUCT_PROMPT, ctx_task_images, temperature=0.1)
        block = clean_structure(resp)
    except Exception:
        block = ""
    if not block:
        return ""
    return ("\nSTRUCTURE (nodes and bars of the truss, transcribed once from the drawings; it overrides the data sheet "
            "for nodes, bars, supports and load positions):\n" + block + "\nEND OF STRUCTURE\n")


def check_sheet(ctx, sheet, ids, images):
    """One check call. Returns (sheet_to_use, status) with status in ok / corrected / kept / failed."""
    resp = safe_chat(ctx, HEADER + CHECK_PROMPT.format(ids=ids, sheet=sheet), images, temperature=0.1)
    if not resp:
        return sheet, "failed"
    verdicts = re.findall(r"VERDICT:\s*(NO CHANGES|CORRECTED)", resp, re.I)
    if not verdicts or verdicts[-1].upper().startswith("NO"):
        return sheet, "ok"
    m = re.search(r"CORRECTED DATA SHEET:?", resp, re.I)
    if m:
        new = clean_sheet(resp[m.end():])
        # Accept the rewrite only if it is a plausible full sheet (not a truncated fragment).
        if len(new) >= 0.6 * len(sheet) and re.search(r"END OF DATA SHEET", resp[m.end():]):
            return new, "corrected"
    # Corrections listed but no usable full sheet: append the list so the solvers see it.
    v = list(re.finditer(r"VERDICT:\s*CORRECTED", resp, re.I))[-1]
    corr = resp[v.end():m.start() if m and m.start() > v.end() else len(resp)].strip()
    if corr:
        corr = corr[:2500]
        return (sheet + "\n\nCORRECTIONS FOUND IN A CHECK (these override the values above):\n" + corr,
                "kept")
    return sheet, "ok"


def answer(ctx) -> str:
    images = list(ctx.context_images) + list(ctx.task_images) + list(ctx.formula_images)
    struct_images = list(ctx.context_images) + list(ctx.task_images)
    subs = find_subquestions(ctx.task_text)
    truss = False
    try:
        truss = is_truss_task(ctx)
    except Exception:
        truss = False

    if not subs:  # 005 path; truss tasks get the STRUCTURE block first
        struct_block = get_structure(ctx, struct_images) if truss else ""
        rules = RULES.format(words=700, tag="")
        if struct_block:
            rules = rules + STRUCT_RULES
        prompt = HEADER + struct_block + "Answer the task on the task pages.\n" + rules
        out = solve(ctx, prompt, images, "", "", reserve=0, sheet_block=struct_block)
        if out.strip():
            return out
        return safe_chat(ctx, HEADER + "Answer the task on the task pages.", images) or "No answer."

    all_ids = ", ".join(subs)
    groups = group_ids(subs, 7)  # same grouping as 001-005

    # Shared data sheet: one transcription of the drawings for all sub-questions.
    sheet = clean_sheet(safe_chat(ctx, HEADER + SHEET_PROMPT.format(ids=all_ids), images,
                                  temperature=0.1))
    struct_block = ""
    if truss and ctx.calls_left > len(groups):
        # Truss task: the second call transcribes nodes and bars instead of checking the sheet.
        struct_block = get_structure(ctx, struct_images)
    elif sheet and ctx.calls_left > len(groups):
        # Geometry check of the sheet, as in 003/005.
        try:
            sheet, _status = check_sheet(ctx, sheet, all_ids, images)
        except Exception:
            pass

    sheet_block = ""
    if sheet:
        sheet_block = ("\nDATA SHEET (transcribed once from the task pages and checked; all sub-questions use it):\n"
                       + sheet + "\nEND OF DATA SHEET\n")
    sheet_block = sheet_block + struct_block
    rules = RULES_SHEET if sheet else RULES
    extra_rules = STRUCT_RULES if struct_block else ""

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
                  + rules.format(words=450 * len(group), tag=tag)
                  + extra_rules)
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
