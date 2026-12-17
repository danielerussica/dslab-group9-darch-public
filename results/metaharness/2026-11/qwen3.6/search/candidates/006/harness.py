"""Candidate 006: 005 plus self-consistency selection on the unused call budget.

005 uses 1-3 of the 10 calls on short tasks and 4-8 on long questions with few sub-question groups, while the
same code gives very different scores from run to run on the same task (for example scores of 0 / 4 / 8 and 6 / 0 / 0).
In 006, where the budget allows, an answer call is sampled 3 times with the same prompt, and the sample whose
FINAL ANSWER agrees most with the other samples (numbers within a tolerance, else words) is returned and passed
on to later sub-questions. A sample that never reaches FINAL ANSWER is not chosen if another one did.
Data sheet, check / truss-structure call, prompts and grouping are exactly those of 005. Long questions whose
groups use the whole budget (7 sub-questions) get one sample per group, i.e. 005's code (noise floor)."""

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
NUM_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:[.,]\d+)?")
WORD_RE = re.compile(r"[A-Za-zÄÖÜäöüß]{4,}")

SAMPLES = 3            # samples per answer call where the budget allows
FIRST_TEMP = 0.2       # same as 005 for the first sample
EXTRA_TEMP = 0.5       # extra samples, for some diversity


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


# ---------------------------------------------------------------- self-consistency selection

def result_numbers(resp):
    """Distinct numbers of the FINAL ANSWER part (comma decimals accepted)."""
    out = []
    for tok in NUM_RE.findall(final_part(resp, limit=1200)):
        try:
            v = float(tok.replace(",", "."))
        except ValueError:
            continue
        if not any(abs(v - w) <= 1e-9 for w in out):
            out.append(v)
    return out


def close(a, b):
    return abs(a - b) <= max(0.02 * max(abs(a), abs(b)), 1e-6)


def num_similarity(a, b):
    if not a or not b:
        return 0.0
    hits = sum(1 for x in a if any(close(x, y) for y in b))
    return hits / float(max(len(a), len(b)))


def word_similarity(ra, rb):
    wa = {w.lower() for w in WORD_RE.findall(final_part(ra, limit=1200))}
    wb = {w.lower() for w in WORD_RE.findall(final_part(rb, limit=1200))}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / float(len(wa | wb))


def similarity(ra, rb):
    na, nb = result_numbers(ra), result_numbers(rb)
    if len(na) >= 2 and len(nb) >= 2:
        return 0.8 * num_similarity(na, nb) + 0.2 * word_similarity(ra, rb)
    return word_similarity(ra, rb)


def pick(cands):
    """Return the candidate that agrees most with the others; ties go to the earliest sample."""
    if len(cands) <= 2:
        return cands[0]
    best, best_score = cands[0], -1.0
    for i, c in enumerate(cands):
        s = sum(similarity(c, d) for j, d in enumerate(cands) if j != i)
        if s > best_score + 1e-9:
            best, best_score = c, s
    return best


def solve_multi(ctx, prompt, images, tag, what, n, reserve, sheet_block=""):
    """Sample the answer call n times; pick the consensus among the samples that reach FINAL ANSWER.
    If none reaches it, one rescue call (if calls_left > reserve), as in 005."""
    samples = []
    for k in range(max(1, n)):
        if ctx.calls_left <= reserve and k > 0:
            break
        resp = safe_chat(ctx, prompt, images, temperature=FIRST_TEMP if k == 0 else EXTRA_TEMP)
        if resp:
            samples.append(resp)
    valid = [s for s in samples if has_final(s)]
    if valid:
        try:
            return pick(valid)
        except Exception:
            return valid[0]
    if samples and ctx.calls_left > reserve:
        draft = samples[0][-12000:]
        rescue = safe_chat(ctx, HEADER + RESCUE.format(what=what, tag=tag, draft=draft,
                                                       sheet=sheet_block), images)
        if rescue.strip():
            return rescue
    return samples[0] if samples else ""


# ---------------------------------------------------------------- 005 helpers (unchanged)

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
        if len(new) >= 0.6 * len(sheet) and re.search(r"END OF DATA SHEET", resp[m.end():]):
            return new, "corrected"
    v = list(re.finditer(r"VERDICT:\s*CORRECTED", resp, re.I))[-1]
    corr = resp[v.end():m.start() if m and m.start() > v.end() else len(resp)].strip()
    if corr:
        corr = corr[:2500]
        return (sheet + "\n\nCORRECTIONS FOUND IN A CHECK (these override the values above):\n" + corr,
                "kept")
    return sheet, "ok"


def plan_samples(n_groups, calls):
    """Samples per group: 1 each; groups get SAMPLES (earliest first, their results feed later ones) while
    the budget keeps one spare call for a rescue."""
    plan = [1] * n_groups
    extra = calls - n_groups - 1
    for g in range(n_groups):
        if extra >= SAMPLES - 1:
            plan[g] = SAMPLES
            extra -= SAMPLES - 1
    return plan


# ---------------------------------------------------------------- main

def answer(ctx) -> str:
    images = list(ctx.context_images) + list(ctx.task_images) + list(ctx.formula_images)
    struct_images = list(ctx.context_images) + list(ctx.task_images)
    subs = find_subquestions(ctx.task_text)
    truss = False
    try:
        truss = is_truss_task(ctx)
    except Exception:
        truss = False

    if not subs:  # 005 path, answer call sampled SAMPLES times
        struct_block = get_structure(ctx, struct_images) if truss else ""
        rules = RULES.format(words=700, tag="")
        if struct_block:
            rules = rules + STRUCT_RULES
        prompt = HEADER + struct_block + "Answer the task on the task pages.\n" + rules
        n = SAMPLES if ctx.calls_left > SAMPLES else 1
        out = solve_multi(ctx, prompt, images, "", "", n, reserve=0, sheet_block=struct_block)
        if out.strip():
            return out
        return safe_chat(ctx, HEADER + "Answer the task on the task pages.", images) or "No answer."

    all_ids = ", ".join(subs)
    groups = group_ids(subs, 7)  # same grouping as 001-005

    sheet = clean_sheet(safe_chat(ctx, HEADER + SHEET_PROMPT.format(ids=all_ids), images,
                                  temperature=0.1))
    struct_block = ""
    if truss and ctx.calls_left > len(groups):
        struct_block = get_structure(ctx, struct_images)
    elif sheet and ctx.calls_left > len(groups):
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

    plan = plan_samples(len(groups), ctx.calls_left)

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
        # Never take calls that the remaining groups need for their first sample.
        n = max(1, min(plan[gi], ctx.calls_left - remaining))
        out = solve_multi(ctx, prompt, images, tag, " to sub-question " + label, n, reserve=remaining,
                          sheet_block=sheet_block)
        if not out.strip():
            out = "(no answer)"
        sections.append("### %s\n%s" % (label, out.strip()))
        known.append("%s: %s" % (label, final_part(out)))

    result = "\n\n".join(sections)
    if not result.strip():
        result = safe_chat(ctx, HEADER + "Answer the task on the task pages.", images) or "No answer."
    return result
