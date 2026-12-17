"""Rollout viewer: a self-contained HTML page per rollout (page left; thought, tool calls and results right;
play/pause, speed, slider, arrow keys) and an index page. It reads only the rollout's own files and the
numeric scores passed in: no solution, no judge reason. Images are referenced by file name, so the folder
can be opened or published as it is.
"""
import html
import json
from pathlib import Path

from PIL import Image

from drawing import agent_tools, canvas

CSS = """
:root{--bg:#f7f7f5;--panel:#fff;--fg:#1d1d1b;--muted:#6b6a66;--line:#e2e1dc;--ok:#1b8a5a;--bad:#c8102e;--acc:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#141517;--panel:#1c1d20;--fg:#e8e8e6;--muted:#9a9a96;--line:#2c2d31;
--ok:#4cc38a;--bad:#ff6b6b;--acc:#6aa8f0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:10px 16px;border-bottom:1px solid var(--line);
position:sticky;top:0;background:var(--bg);z-index:2}
header h1{font-size:15px;margin:0 12px 0 0}button,select{font:inherit;padding:4px 10px;border:1px solid var(--line);
border-radius:6px;background:var(--panel);color:var(--fg);cursor:pointer}input[type=range]{flex:1;min-width:160px}
#label{font-variant-numeric:tabular-nums;color:var(--muted)}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(320px,2fr);gap:16px;padding:16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
#pages img{width:100%;display:block;border:1px solid var(--line);border-radius:6px;margin-bottom:10px;background:#fff}
.step{display:none;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.step.on{display:block}.step h2{font-size:13px;margin:0 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.thought{white-space:pre-wrap;margin:0 0 12px}.call{border-left:3px solid var(--ok);padding:4px 0 4px 10px;margin:8px 0}
.call.fail{border-color:var(--bad)}.call b{font-family:ui-monospace,monospace}.call pre{margin:4px 0 0;white-space:pre-wrap;
word-break:break-word;font:12px/1.4 ui-monospace,monospace;color:var(--muted);max-height:220px;overflow:auto}
.err{color:var(--bad)}.scores{margin-top:12px;padding-top:10px;border-top:1px solid var(--line);font-size:15px}
"""

JS = """
const steps=[...document.querySelectorAll('.step')],range=document.getElementById('range'),
label=document.getElementById('label'),pages=document.getElementById('pages'),play=document.getElementById('play'),
speed=document.getElementById('speed');let i=0,timer=null;
function show(k){i=Math.max(0,Math.min(steps.length-1,k));steps.forEach((s,j)=>s.classList.toggle('on',j===i));
range.value=i;label.textContent=(i===0?'start':'turn '+i)+' / '+(steps.length-1);
pages.innerHTML='';JSON.parse(steps[i].dataset.frames).forEach(f=>{const im=document.createElement('img');im.src=f;
im.alt='page';pages.appendChild(im);});}
function stop(){clearInterval(timer);timer=null;play.textContent='Play';}
play.onclick=()=>{if(timer){stop();return;}play.textContent='Pause';timer=setInterval(()=>{if(i>=steps.length-1){stop();}
else show(i+1);},2500/parseFloat(speed.value));};
speed.onchange=()=>{if(timer){stop();play.click();}};range.oninput=()=>show(+range.value);
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(i+1);if(e.key==='ArrowLeft')show(i-1);
if(e.key===' '){e.preventDefault();play.click();}});show(0);
"""


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _frames(folder: Path, n: int, previous: list[str]) -> list[str]:
    names = sorted(p.name for p in folder.glob(f"frame-{n:02d}-*.png"))
    return names or previous


def _call_html(call: dict | None, result: dict) -> str:
    ok = result.get("ok")
    body = result.get("result") if ok else None
    extra = f'<pre>{_e(json.dumps(body, ensure_ascii=False))}</pre>' if body is not None else ""
    err = f'<div class="err">{_e(result.get("error"))}</div>' if result.get("error") else ""
    args = f'<pre>{_e(json.dumps(call.get("args", {}), ensure_ascii=False))}</pre>' if call else ""
    return f'<div class="call{"" if ok else " fail"}"><b>{_e(result.get("tool"))}</b>{args}{extra}{err}</div>'


def _turns_html(rollout_dir: Path, scores: dict | None = None) -> str:
    """Fallback: one step per turn, each with its rendered frame."""
    folder = Path(rollout_dir)
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").is_file() else {}
    frames = _frames(folder, 0, [])
    steps = [f'<section class="step" data-frames="{_e(json.dumps(frames))}"><h2>Start</h2>'
             f'<p class="thought">The blank exam page.</p></section>']
    turn_files = sorted(folder.glob("turn-*.json"))
    for k, path in enumerate(turn_files, 1):
        t = json.loads(path.read_text())
        frames = _frames(folder, t.get("turn", k), frames)
        pool = list(t.get("calls") or [])
        calls = []
        for r in t.get("results") or []:  # results run in execution order (finish last); pair each with its call
            match = next((c for c in pool if c.get("tool") == r.get("tool")), None)
            if match is not None:
                pool.remove(match)
            calls.append(_call_html(match, r))
        err = f'<div class="err">{_e(t["error"])}</div>' if t.get("error") else ""
        score = ""
        if k == len(turn_files) and scores:
            score = '<div class="scores">' + " &middot; ".join(
                f"{_e(name)}: <b>{_e(value)}</b>" for name, value in scores.items()) + "</div>"
        steps.append(f'<section class="step" data-frames="{_e(json.dumps(frames))}"><h2>Turn {k}</h2>'
                     f'<p class="thought">{_e(t.get("thought") or "")}</p>{err}{"".join(calls)}{score}</section>')
    title = f'{meta.get("drawer", "")} · {meta.get("exam", "")} task {meta.get("task", "")}'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Rollout {_e(title)}</title><style>{CSS}</style></head>
<body><header><h1>{_e(title)}</h1><button id="play">Play</button>
<select id="speed" aria-label="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option>
<option value="2">2×</option><option value="4">4×</option></select>
<input id="range" type="range" min="0" max="{len(steps) - 1}" value="0" aria-label="step"><span id="label"></span></header>
<main><div id="pages"></div><div>{"".join(steps)}</div></main><script>{JS}</script></body></html>"""


def _same(a, b, tol: float = 0.5) -> bool:
    """Equal, with numbers allowed to differ by tol (rounding in older logs)."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    return a == b


def _clamp_box(box: list, size: tuple) -> list:
    """The zoom box as the agent's crop uses it (harness.zoom): integers, inside the page."""
    w, h = size
    return [max(0, min(int(v), lim)) for v, lim in zip(box, (w, h, w, h))]


def replay_steps(rollout_dir: Path) -> dict:
    """Replays the logged tool calls on the blank page: one step per tool call, and one per drawn element.
    The tools are exact, so the replay rebuilds the drawing; if it does not match final.json, mode is "turns"."""
    folder = Path(rollout_dir)
    base = sorted(p.name for p in folder.glob("frame-00-*.png"))
    fallback = {"mode": "turns", "steps": [], "elements": {}, "pages": base}
    if not base or not (folder / "final.json").is_file():
        return fallback
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").is_file() else {}
    board = agent_tools.Board(pages=[Image.open(folder / n).convert("RGB") for n in base],
                              px_per_cm=meta.get("px_per_cm", 38.1))
    steps = [{"turn": 0, "kind": "start", "call": None, "ids": [], "new": [], "image": None, "zoom": None}]
    seen = {}  # every element ever drawn: earlier steps show elements that a later step erases

    def step(n, kind, i, new=(), image=None, zoom=None):
        seen.update(board.elements)
        steps.append({"turn": n, "kind": kind, "call": i, "ids": list(board.elements), "new": list(new),
                      "image": image, "zoom": zoom})

    for path in sorted(folder.glob("turn-*.json")):
        t = json.loads(path.read_text())
        n, calls, logged = t.get("turn"), t.get("calls") or [], t.get("results") or []
        if t.get("error") or not calls:
            step(n, "turn", None)
            continue
        allowed = calls[:agent_tools.MAX_CALLS_PER_TURN]
        ordered = [c for c in allowed if c.get("tool") != "finish"] + [c for c in allowed if c.get("tool") == "finish"]
        for i, call in enumerate(ordered + calls[agent_tools.MAX_CALLS_PER_TURN:]):
            res = logged[i] if i < len(logged) else {}
            image, zoom = None, None  # what the agent is shown: a reference page, or a crop of a page
            img = res.get("image") if res.get("ok") else None
            if img and img.get("kind") == "page":
                name = f"ref-{img.get('index')}.png"
                image = name if (folder / name).is_file() else None
            elif img and img.get("kind") == "zoom" and 0 <= img.get("page", 0) < len(board.pages):
                zoom = {"page": img.get("page", 0), "box": _clamp_box(img.get("box"), board.size)}
            els = (call.get("args") or {}).get("elements") if isinstance(call.get("args"), dict) else None
            if i < len(ordered) and call.get("tool") == "draw" and isinstance(els, list) and res.get("ok"):
                added = False
                for el in els:
                    r = agent_tools.draw(board, [el], **{k: v for k, v in call["args"].items() if k != "elements"})
                    if r["ids"]:
                        added = True
                        step(n, "element", i, r["ids"])
                if not added:
                    step(n, "call", i)
            else:
                if i < len(ordered) and res.get("ok") is not False:  # a call that failed in the run changes nothing
                    agent_tools.run_tool(board, call)
                step(n, "call", i, image=image, zoom=zoom)
    final = json.loads((folder / "final.json").read_text())["elements"]
    if not _same(json.loads(json.dumps(board.spec()["elements"])), final):
        return fallback
    return {"mode": "animated", "steps": steps, "elements": json.loads(json.dumps(seen)), "pages": base}


ANIM_JS = """
const D=JSON.parse(document.getElementById('data').textContent),C=COLORS,steps=[...document.querySelectorAll('.step')],
range=document.getElementById('range'),label=document.getElementById('label'),play=document.getElementById('play'),
speed=document.getElementById('speed'),pages=document.getElementById('pages');let i=0,timer=null;
const imgs=D.pages.map(src=>{const im=new Image();im.src=src;return im;});
const cvs=[...pages.querySelectorAll('canvas')];
function line(g,a,b,dash){g.setLineDash(dash?[12,8]:[]);g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke();}
function draw(k){const s=D.steps[k];cvs.forEach((c,p)=>{const im=imgs[p];if(!im.complete)return;c.width=im.naturalWidth;
c.height=im.naturalHeight;const g=c.getContext('2d');g.drawImage(im,0,0);g.lineCap='round';g.lineJoin='round';
s.ids.forEach(id=>{const e=D.elements[id];if((e.page||0)!==p)return;const col=C[e.color]||C.black,neu=s.new.includes(id);
g.strokeStyle=col;g.fillStyle=col;g.lineWidth=neu?7:4;g.shadowColor=neu?'rgba(255,190,0,.9)':'transparent';g.shadowBlur=neu?14:0;
const dash=e.style==='dashed';let anchor;
if(e.type==='line'||e.type==='arrow'){line(g,e.from,e.to,dash);if(e.type==='arrow'){const t=Math.atan2(e.to[1]-e.from[1],e.to[0]-e.from[0]);
g.setLineDash([]);g.beginPath();g.moveTo(e.to[0],e.to[1]);g.lineTo(e.to[0]-16*Math.cos(t-.4),e.to[1]-16*Math.sin(t-.4));
g.lineTo(e.to[0]-16*Math.cos(t+.4),e.to[1]-16*Math.sin(t+.4));g.closePath();g.fill();}
anchor=[(e.from[0]+e.to[0])/2+6,(e.from[1]+e.to[1])/2+4];}
else if(e.type==='polyline'){g.setLineDash(dash?[12,8]:[]);g.beginPath();e.points.forEach((q,j)=>j?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1]));
g.stroke();anchor=[e.points[0][0]+6,e.points[0][1]+4];}
else if(e.type==='point'){g.beginPath();g.arc(e.at[0],e.at[1],neu?9:6,0,7);g.fill();anchor=[e.at[0]+8,e.at[1]-22];}
else{anchor=e.at;}
if(e.label){g.shadowBlur=0;g.font='18px DejaVu Sans, sans-serif';g.textBaseline='top';g.fillText(e.label,anchor[0],anchor[1]);}});});}
const view=document.getElementById('view'),seen=document.getElementById('seen');
function camera(s){cvs.forEach((c,p)=>{const im=imgs[p],W=im.naturalWidth||1,H=im.naturalHeight||1,z=s.zoom;
if(!z||z.page!==p){c.style.transform='none';c.style.clipPath='inset(0 0 0 0)';return;}
const [x0,y0,x1,y1]=z.box,k=Math.min(W/(x1-x0),H/(y1-y0)),cx=(x0+x1)/2/W,cy=(y0+y1)/2/H;
c.style.transform=`translate(${(0.5-k*cx)*100}%,${(0.5-k*cy)*100}%) scale(${k})`;
c.style.clipPath=`inset(${y0/H*100}% ${100-x1/W*100}% ${100-y1/H*100}% ${x0/W*100}%)`;});
view.style.display=s.image?'block':'none';if(s.image)view.src=s.image;
seen.textContent=s.zoom?`The agent zooms in: page ${s.zoom.page}, box [${s.zoom.box.join(', ')}]`:
s.image?'The agent looks at a reference page again':'';}
function show(k){i=Math.max(0,Math.min(steps.length-1,k));steps.forEach((s,j)=>s.classList.toggle('on',j===i));range.value=i;
const s=D.steps[i];label.textContent=(s.turn?'turn '+s.turn:'start')+' · step '+i+' / '+(steps.length-1);draw(i);camera(s);}
imgs.forEach(im=>im.onload=()=>{draw(i);camera(D.steps[i]);});
function stop(){clearTimeout(timer);timer=null;play.textContent='Play';}
function tick(){if(i>=steps.length-1){stop();return;}show(i+1);const s=D.steps[i];
timer=setTimeout(tick,(s.zoom||s.image?2600:900)/parseFloat(speed.value));}
play.onclick=()=>{if(timer){stop();return;}play.textContent='Pause';timer=setTimeout(tick,0);};speed.onchange=()=>{if(timer){stop();play.click();}};range.oninput=()=>show(+range.value);
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(i+1);if(e.key==='ArrowLeft')show(i-1);
if(e.key===' '){e.preventDefault();play.click();}});show(0);
"""


def _animated_html(rollout_dir: Path, replay: dict, scores: dict | None) -> str:
    folder = Path(rollout_dir)
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").is_file() else {}
    turns = {}
    for path in sorted(folder.glob("turn-*.json")):
        t = json.loads(path.read_text())
        allowed = (t.get("calls") or [])[:agent_tools.MAX_CALLS_PER_TURN]
        order = ([c for c in allowed if c.get("tool") != "finish"] + [c for c in allowed if c.get("tool") == "finish"]
                 + (t.get("calls") or [])[agent_tools.MAX_CALLS_PER_TURN:])
        turns[t.get("turn")] = (t, order)
    sections = []
    for k, s in enumerate(replay["steps"]):
        if s["kind"] == "start":
            sections.append('<section class="step"><h2>Start</h2><p class="thought">The blank exam page.</p></section>')
            continue
        t, order = turns.get(s["turn"], ({}, []))
        results = t.get("results") or []
        items = []
        for j, call in enumerate(order):
            res = results[j] if j < len(results) else {}
            done = s["call"] is not None and j <= s["call"]
            cls = "call" + (" fail" if done and not res.get("ok") else "") + (" now" if j == s["call"] else "") + \
                ("" if done else " pending")
            body = ""
            if done:
                shown = res.get("result") if res.get("ok") else None
                body = (f'<pre>{_e(json.dumps(shown, ensure_ascii=False))}</pre>' if shown is not None else "") + \
                       (f'<div class="err">{_e(res.get("error"))}</div>' if res.get("error") else "")
            if j == s["call"] and (s.get("image") or s.get("zoom")):
                body += '<div class="seen">shown on the left as the agent sees it</div>'
            args = f'<pre>{_e(json.dumps(call.get("args", {}), ensure_ascii=False))}</pre>' if j == s["call"] else ""
            items.append(f'<div class="{cls}"><b>{_e(call.get("tool"))}</b>{args}{body}</div>')
        if s["kind"] == "element":
            el = replay["elements"][s["new"][0]]
            items.insert(0, f'<div class="drawing">drawing {_e(s["new"][0])}: {_e(el.get("type"))} '
                            f'{_e(el.get("color"))} {_e(el.get("label") or "")}</div>')
        err = f'<div class="err">{_e(t["error"])}</div>' if t.get("error") else ""
        score = ""
        if k == len(replay["steps"]) - 1 and scores:
            score = '<div class="scores">' + " &middot; ".join(
                f"{_e(name)}: <b>{_e(value)}</b>" for name, value in scores.items()) + "</div>"
        sections.append(f'<section class="step"><h2>Turn {_e(s["turn"])}</h2><p class="thought">{_e(t.get("thought") or "")}</p>'
                        f'{err}{"".join(items)}{score}</section>')
    data = json.dumps({"pages": replay["pages"], "elements": replay["elements"],
                       "steps": [{"turn": s["turn"], "ids": s["ids"], "new": s["new"], "zoom": s.get("zoom"),
                                  "image": s.get("image")} for s in replay["steps"]]})
    data = data.replace("<", "\\u003c")
    colors = json.dumps({k: "rgb(%d,%d,%d)" % v for k, v in canvas.COLORS.items()})
    title = f'{meta.get("drawer", "")} · {meta.get("exam", "")} task {meta.get("task", "")}'
    css = CSS + ".call.now{background:rgba(255,190,0,.12)}.call.pending{opacity:.45}.drawing{font-weight:600;margin:6px 0}" \
                ".seen{color:var(--acc);font-size:12px;margin-top:4px}#pages{position:relative}" \
                ".pg{overflow:hidden;border:1px solid var(--line);border-radius:6px;margin-bottom:10px;background:#d9d9d4}" \
                "#pages canvas{width:100%;display:block;background:#fff;transform-origin:0 0;clip-path:inset(0 0 0 0);" \
                "transition:transform .7s ease,clip-path .7s ease}" \
                "#view{position:absolute;inset:0;width:100%;object-fit:contain;object-position:top;background:var(--bg);" \
                "display:none;border:1px solid var(--line);border-radius:6px}" \
                "#seen{font-size:12px;color:var(--muted);margin:0 0 6px;min-height:1.4em}"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Rollout {_e(title)}</title><style>{css}</style></head>
<body><header><h1>{_e(title)}</h1><button id="play">Play</button>
<select id="speed" aria-label="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option>
<option value="2">2×</option><option value="4">4×</option></select>
<input id="range" type="range" min="0" max="{len(sections) - 1}" value="0" aria-label="step"><span id="label"></span></header>
<main><div><div id="seen"></div><div id="pages">{"".join(f'<div class="pg"><canvas aria-label="page {p}"></canvas></div>' for p in range(len(replay["pages"])))}<img id="view" alt="reference page"></div></div><div>{"".join(sections)}</div></main>
<script type="application/json" id="data">{data}</script><script>const COLORS={colors};{ANIM_JS}</script></body></html>"""


def rollout_html(rollout_dir: Path, scores: dict | None = None) -> str:
    """Step by step (one step per tool call and per drawn element) when the replay matches the log, else per turn."""
    replay = replay_steps(rollout_dir)
    return _animated_html(rollout_dir, replay, scores) if replay["mode"] == "animated" else _turns_html(rollout_dir, scores)


def write_rollout(rollout_dir: Path, scores: dict | None = None) -> Path:
    path = Path(rollout_dir) / "viewer.html"
    path.write_text(rollout_html(rollout_dir, scores))
    return path


def index_html(rows: list[dict]) -> str:
    """rows: {exam, task, drawer, run, geometry, answer, href}; one table row per task, one column per drawer."""
    drawers = sorted({r["drawer"] for r in rows})
    tasks = sorted({(r["exam"], r["task"]) for r in rows})
    head = "".join(f"<th>{_e(d)}</th>" for d in drawers)
    body = []
    for exam, task in tasks:
        cells = []
        for d in drawers:
            links = [f'<a href="{_e(r["href"])}">run {_e(r["run"])}: {_e(r.get("geometry"))} / {_e(r.get("answer"))}</a>'
                     for r in sorted(rows, key=lambda r: r["run"]) if (r["exam"], r["task"], r["drawer"]) == (exam, task, d)]
            cells.append("<td>" + "<br>".join(links) + "</td>")
        body.append(f"<tr><th>{_e(exam)} task {_e(task)}</th>{''.join(cells)}</tr>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Draw-to-solve rollouts</title><style>{CSS}
table{{border-collapse:collapse;margin:16px}}td,th{{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}}
a{{color:var(--acc)}}</style></head><body><header><h1>Draw-to-solve rollouts</h1>
<span id="label">geometry score / answer score, each 0-10</span></header>
<table><tr><th>task</th>{head}</tr>{''.join(body)}</table></body></html>"""
