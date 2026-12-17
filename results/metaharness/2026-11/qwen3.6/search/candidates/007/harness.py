"""Candidate 007: 005 plus a short block of course principles in every answer (and rescue) call.

The traces of 003/005 show conceptual errors that no transcription fix can repair: the model calls a funicular
through three given points "impossible", superposes funicular polygons of separate loads, draws a thrust line
straight across a point load, loops for thousands of tokens on "the reaction at 1 is horizontal", and braces every
bay of a hall instead of the minimum set of bracing planes. 007 gives every answer call the same generic block of
principles of this course (graphic statics, funiculars, three-hinged systems, trusses, bracing, sizing). These are
textbook rules of the course, not facts of any exam.

Everything else (sub-question detection, data sheet, check call, truss STRUCTURE call, grouping, rescue logic,
token budgets) is exactly 005. The data sheet, check and STRUCTURE calls do NOT get the principles, so the
transcriptions are unchanged; only the solving prompts differ."""

import re
from collections import Counter

HEADER = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
The images are, in this order: the introduction page of the exam if there is one, the page or pages of the task,
then the formula sheet and tables you are allowed to use.
Answer in the language of the task.
"""

HEADER_NOFORM = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
The images are, in this order: the introduction page of the exam if there is one, then the page or pages of the task.
"""

PRINCIPLES = """COURSE PRINCIPLES (graphic statics as taught in this course; apply them, do not question them):
P1. Funicular (cable, arch, thrust line) for vertical loads: for ANY loading there is a funicular for every value of
    the horizontal thrust H, and exactly ONE through two supports and one more given point. It is never "impossible".
    Its shape is the bending-moment diagram M0(x) of a simply supported beam with the same loads, scaled by 1/H:
    the vertical distance from the closing line (straight line joining the two supports) is z(x) = M0(x) / H.
    So H = M0 at the given point / z at that point. Do NOT superpose the polygons of separate loads.
P2. Shape rules: straight between point loads with a kink at every point load; parabolic under a uniform line
    load; straight where there is no load. The steepest segment carries the largest force (usually at a support).
P3. Force diagram (Kraefteplan): loads drawn head to tail on the load line; pole O at horizontal distance H from the
    load line; each ray is parallel to one funicular segment and its length is that segment's force. The ray
    parallel to the closing line splits the load line into the two support reactions. More rise/sag means smaller H
    and smaller forces; less rise means larger forces. Uniform load w over span L with sag/rise f: H = w L^2 / (8 f).
P4. Each support reaction is parallel to the funicular segment that meets that support. A HORIZONTAL reaction at a
    support means the funicular is horizontal there: its vertex (lowest point of a cable, highest of an arch) lies
    at that support, and the vertical reaction there is zero. Supports at different heights: in moment equilibrium
    about one support, include H times the height difference.
P5. Three-hinged arch or frame: the thrust line passes through all three hinges. The bending moment in a member is
    the thrust-line force times its perpendicular distance to the member axis (equivalently H times the vertical
    distance); it is largest where the member is farthest from the thrust line (usually at frame corners).
    A frame shaped like the thrust line has no bending.
P6. Trusses: plane truss statically determinate and stable if 2k = s + r (k nodes, s bars, r reactions) and the
    bars form triangles. Zero-force bars: at an unloaded node with two non-collinear bars both are zero; at an
    unloaded node with three bars, two collinear, the third is zero. Method of sections: take moments about the
    intersection point of two cut bars. Under gravity a simply supported truss has the top chord in compression
    (blue) and the bottom chord in tension (red); chord force = M / lever arm, diagonal from the shear force.
P7. Stability and bracing: a rectangle with hinged corners is a mechanism. A plane is stabilized by one diagonal bar
    (or a cross of cables, which only take tension), a shear wall, or a rigid (moment) frame. A building needs at
    least three vertical bracing planes whose lines are not all parallel and do not meet in one point, plus a stiff
    or braced roof/floor plane connecting them. Ask for the MINIMUM number: brace one bay per plane, not every bay.
P8. Sizing: tension A >= N / f_d; compression also check buckling, N_cr = pi^2 E I / L_k^2; bending W >= M / f_d.
    Simply supported beam: M_max = q L^2 / 8 (uniform), P L / 4 (point load at midspan); cantilever q L^2 / 2.
    Take strengths, E and section values from the formula sheet and tables. Tension red, compression blue.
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
        rescue = safe_chat(ctx, HEADER + PRINCIPLES + RESCUE.format(what=what, tag=tag, draft=draft,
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

    if not subs:  # 005 path plus the principles
        struct_block = get_structure(ctx, struct_images) if truss else ""
        rules = RULES.format(words=700, tag="")
        if struct_block:
            rules = rules + STRUCT_RULES
        prompt = HEADER + PRINCIPLES + struct_block + "Answer the task on the task pages.\n" + rules
        out = solve(ctx, prompt, images, "", "", reserve=0, sheet_block=struct_block)
        if out.strip():
            return out
        return safe_chat(ctx, HEADER + PRINCIPLES + "Answer the task on the task pages.", images) or "No answer."

    all_ids = ", ".join(subs)
    groups = group_ids(subs, 7)  # same grouping as 001-005

    # Shared data sheet: one transcription of the drawings for all sub-questions (no principles here).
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
                  + PRINCIPLES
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
        result = safe_chat(ctx, HEADER + PRINCIPLES + "Answer the task on the task pages.", images) or "No answer."
    return result
