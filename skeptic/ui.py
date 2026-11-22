"""HTML pieces for the Streamlit demo (app.py): the answer card, the investigation timeline, the gates
that sent answers back, the skeptic critic's review and the hypothesis ledger.

Everything shown comes from a run's trace. Tool output can contain document text, including planted
instructions, so every string is HTML-escaped before it goes on the page. The functions are pure
(trace in, HTML string out), which keeps app.py to layout and makes them testable without a browser.
"""
import html
import json
from datetime import datetime

from .agent import harness

# ------------------------------------------------------------------ vocabulary
CATEGORY = {**{t: "evidence" for t in harness.EVIDENCE_TOOLS}, **{t: "check" for t in harness.CHECK_TOOLS},
            **{t: "physics" for t in harness.PHYSICS_TOOLS}, **{t: "ledger" for t in harness.LEDGER_TOOLS},
            "submit_answer": "answer"}
LABEL = {
    "get_facts": "Look up recorded values", "search_text": "Search the reports", "read_text": "Read a report passage",
    "list_channels": "List rig-log channels", "edr_stats": "Rig-log statistics", "edr_values": "Rig-log values",
    "check_stuck_channel": "Frozen-sensor check", "check_clock_offset": "Clock-offset check", "check_depths": "Depth check",
    "check_surveys": "Survey check", "check_block_weight": "Block-weight drift check", "check_series_continuity": "Outlier check",
    "interpret_units": "Unit check", "check_tfa": "Nozzle-area check", "calculate": "Calculate",
    "pump_output": "Pump output", "bit_hydraulics": "Bit hydraulics", "hookload_model": "Fit torque-and-drag model",
    "friction_identifiability": "Can friction be determined?", "friction_by_trip": "Friction trip by trip",
    "check_hookload_physics": "Hook-load physics check", "trip_tank_displacement": "Trip-tank displacement",
    "add_hypothesis": "Add a hypothesis", "update_hypothesis": "Update a hypothesis", "submit_answer": "Submit an answer",
}
VERDICT = {"answer": ("ANSWER", "good"), "no_fault": ("NO FAULT", "good"), "fault_found": ("FAULT FOUND", "bad"),
           "abstain": ("ABSTAIN", "warn"), "unexplained": ("UNEXPLAINED", "info")}
LONG_ARGS = {"explanation", "statement", "predicts", "test", "note", "evidence", "text", "cause", "wrong_source", "quantity"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextArea textarea, .stSelectbox, .stButton button { font-family: 'Inter', sans-serif; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #1D1233 0%, #120B20 100%); border-right: 1px solid #2E2248; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #2A1A4A 0%, #120B20 55%, #0B0714 100%); }
.stButton button[kind="primary"] { background: #FDD023; color: #1A1130; border: 0; font-weight: 700; }
.stButton button[kind="primary"]:hover { background: #FFE15A; color: #1A1130; }
.sk-kicker { color: #FDD023; font-weight: 700; letter-spacing: .22em; font-size: .78rem; text-transform: uppercase; }
.sk-title { font-size: 3.1rem; font-weight: 800; letter-spacing: .04em; color: #fff; margin: .1rem 0 .2rem 0;
            text-shadow: 0 0 28px rgba(253, 208, 35, .25); }
.sk-tag { color: #CFC3EA; font-size: 1.05rem; max-width: 760px; }
.sk-badges { margin-top: .7rem; }
.sk-badge { display: inline-block; padding: .18rem .65rem; margin: 0 .4rem .3rem 0; border-radius: 999px; font-size: .78rem;
            border: 1px solid #3A2C5A; color: #CFC3EA; background: #1A1130; }
.sk-card { background: rgba(26, 17, 48, .92); border: 1px solid #3A2C5A; border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: 1rem; }
.sk-h { color: #FDD023; font-weight: 700; letter-spacing: .16em; font-size: .75rem; text-transform: uppercase; margin: .2rem 0 .7rem 0; }
.sk-muted { color: #A89CC8; font-size: .86rem; }
.sk-verdict { display: flex; gap: 2rem; align-items: center; flex-wrap: wrap; }
.sk-vlabel { font-size: 2.2rem; font-weight: 800; letter-spacing: .06em; }
.sk-vvalue { font-size: 2.2rem; font-weight: 700; color: #fff; }
.sk-vunit { font-size: 1rem; color: #A89CC8; margin-left: .3rem; }
.good { color: #3DDC97; } .bad { color: #FF6B5E; } .warn { color: #F5B83D; } .info { color: #C9A7FF; }
.sk-conf { width: 180px; height: 8px; background: #2E2248; border-radius: 99px; overflow: hidden; margin-top: .35rem; }
.sk-conf > div { height: 100%; background: linear-gradient(90deg, #BA8A00, #FDD023); }
.sk-explain { color: #F3EEFB; font-size: 1rem; line-height: 1.55; margin-top: .9rem; }
.sk-step { display: grid; grid-template-columns: 2.6rem 5.6rem minmax(0, 1fr); gap: .7rem; align-items: center;
           padding: .55rem .2rem; border-bottom: 1px solid #2A1F42; }
.sk-step:last-child { border-bottom: 0; }
.sk-id { color: #A89CC8; font-family: Menlo, monospace; font-size: .8rem; }
.sk-cat { font-size: .66rem; font-weight: 700; letter-spacing: .1em; text-align: center; padding: .16rem .3rem; border-radius: 6px; border: 1px solid; }
.sk-cat.evidence { color: #3FD0E3; border-color: #1F6E7A; } .sk-cat.check { color: #B39DFF; border-color: #4E3E8A; }
.sk-cat.physics { color: #FDD023; border-color: #7A6312; } .sk-cat.ledger { color: #E4B4FF; border-color: #6E4A8A; }
.sk-cat.answer { color: #FFFFFF; border-color: #6E6680; }
.sk-tool { color: #FFFFFF; font-weight: 600; font-size: .92rem; }
.sk-args { color: #A89CC8; font-size: .8rem; margin-top: .1rem; }
.sk-top { display: flex; justify-content: space-between; align-items: baseline; gap: .3rem 1rem; flex-wrap: wrap; }
.sk-res { font-size: .82rem; text-align: right; margin-left: auto; }
.sk-list { margin: .2rem 0 0 1.1rem; padding: 0; color: #F3EEFB; font-size: .9rem; line-height: 1.5; }
.sk-list li { margin-bottom: .35rem; }
.sk-pill { display: inline-block; font-size: .7rem; font-weight: 700; letter-spacing: .08em; padding: .12rem .55rem; border-radius: 999px; }
.sk-pill.good { background: rgba(61, 220, 151, .15); } .sk-pill.bad { background: rgba(255, 107, 94, .15); }
.sk-pill.warn { background: rgba(245, 184, 61, .15); } .sk-pill.info { background: rgba(201, 167, 255, .15); }
.sk-hyp { padding: .6rem 0; border-bottom: 1px solid #2A1F42; } .sk-hyp:last-child { border-bottom: 0; }
.sk-step-intro { display: flex; gap: 1rem; } .sk-step-intro > div { flex: 1; }
.sk-num { color: #FDD023; font-weight: 800; font-size: 1.4rem; }
</style>
"""


def esc(x, n=None):
    """HTML-escaped text, cut to n characters."""
    s = "" if x is None else str(x)
    return html.escape(s if n is None or len(s) <= n else s[:n - 1] + "…")


def parse(call):
    """A tool call's output as a dict (the injection-guard note, if any, is dropped)."""
    try:
        return json.loads(str(call.get("text", "")).split(" [GUARD:")[0])
    except (json.JSONDecodeError, TypeError):
        return {}


def when(s):
    """'2020-12-13 00:00' -> '13 Dec 00:00'."""
    try:
        t = datetime.fromisoformat(str(s).replace("T", " "))
        return f"{t.day} {t:%b %H:%M}"
    except ValueError:
        return str(s)


# ------------------------------------------------------------------ one tool call
def args_text(name, args):
    """The arguments that matter, in a short readable line."""
    a = dict(args or {})
    if name == "submit_answer":
        parts = [a.get("verdict", "?")]
        if a.get("value") is not None:
            parts.append(f"value {a['value']}")
        if a.get("confidence") is not None:
            parts.append(f"confidence {a['confidence']}")
        return " · ".join(map(str, parts))
    if name == "add_hypothesis":
        return a.get("statement", "")
    if name == "update_hypothesis":
        return f"{a.get('id', '?')} → {a.get('status', '?')}" + (f" · evidence {a['evidence']}" if a.get("evidence") else "")
    parts = []
    if a.get("start") or a.get("end"):
        parts.append(f"{when(a.pop('start', '…'))} → {when(a.pop('end', '…'))}")
    if "query" in a:
        parts.append(f"“{a.pop('query')}”")
    parts += [f"{k} {v}" for k, v in a.items() if k not in LONG_ARGS and v not in (None, "")]
    return " · ".join(parts)


def result_text(call):
    """(short result, css class) for a tool call."""
    out = parse(call)
    if call.get("guard_hits"):
        return "instruction-like text found: treated as data", "warn"
    if "error" in out:
        return f"error: {out['error']}", "bad"
    name = call.get("name")
    if name == "submit_answer":
        return ("accepted", "good") if out.get("accepted") else ("sent back by the gates", "bad")
    verdict = call.get("verdict") or out.get("verdict")
    if verdict:
        cls = "good" if verdict in ("identifiable", "consistent with friction", "not stuck", "aligned", "consistent") else "warn"
        return verdict, cls
    if name == "friction_by_trip":
        mus = [t["mu_open"] for t in out.get("trips", [])]
        return (f"{len(mus)} trips, friction {min(mus):.2f}–{max(mus):.2f}" if mus else "no trips"), "info"
    if name == "get_facts":
        return f"{out.get('summary', {}).get('n', 0)} recorded values", "info"
    if name == "search_text":
        return f"{len(out.get('hits', []))} passages", "info"
    if name == "calculate":
        return f"= {out.get('result')}", "info"
    if name in ("add_hypothesis", "update_hypothesis"):
        return f"{out.get('added') or out.get('updated', '')} on the ledger", "info"
    if name == "hookload_model":
        return f"fit RMSE {out.get('rmse_klb')} klb", "info"
    return "", "info"


def step_html(call):
    name = call.get("name", "?")
    res, cls = result_text(call)
    return (f'<div class="sk-step"><div class="sk-id">{esc(call.get("id"))}</div>'
            f'<div class="sk-cat {CATEGORY.get(name, "answer")}">{CATEGORY.get(name, "tool").upper()}</div>'
            f'<div><div class="sk-top"><span class="sk-tool">{esc(LABEL.get(name, name))}</span>'
            f'<span class="sk-res {cls}">{esc(res, 90)}</span></div>'
            f'<div class="sk-args">{esc(args_text(name, call.get("args")), 140)}</div></div></div>')


def timeline(calls):
    """Every tool call as a row: id, kind of tool, what it did, what came back."""
    if not calls:
        return '<div class="sk-muted">Waiting for the first tool call…</div>'
    return "".join(step_html(c) for c in calls)


# ------------------------------------------------------------------ the answer
def answer_card(trace, score=None):
    a = trace.get("answer") or {}
    label, cls = VERDICT.get(a.get("verdict"), (str(a.get("verdict", "none")).upper(), "info"))
    if a.get("fallback"):
        label = "ABSTAIN · NO ANSWER PASSED THE GATES"
    value = ""
    if a.get("value") is not None:
        unit = "" if str(a.get("unit", "")).lower() in ("", "dimensionless", "none", "-") else a.get("unit")
        value = f'<div><div class="sk-muted">Value</div><span class="sk-vvalue">{esc(a["value"])}</span><span class="sk-vunit">{esc(unit)}</span></div>'
    conf = a.get("confidence")
    conf_html = ""
    if isinstance(conf, (int, float)):
        conf_html = (f'<div><div class="sk-muted">Confidence {conf:.0%}</div>'
                     f'<div class="sk-conf"><div style="width:{max(0, min(1, conf)) * 100:.0f}%"></div></div></div>')
    meta = (f'{trace.get("n_calls", len(trace.get("calls", [])))} tool calls · {trace.get("steps", "?")} steps · '
            f'{trace.get("seconds", "?")} s · ${trace.get("usage", {}).get("cost_usd", 0):.4f}')
    bench = ""
    if score is not None:
        ok = score.get("correct")
        bench = (f'<div><div class="sk-muted">Benchmark key</div><span class="sk-pill {"good" if ok else "bad"}">'
                 f'{"CORRECT" if ok else "WRONG"}</span> <span class="sk-muted">{esc(score.get("reason"), 120)}</span></div>')
    ft = str(a.get("fault_type") or "")
    fault = f' <span class="sk-muted">· {esc(ft.replace("_", " "))}</span>' if a.get("verdict") == "fault_found" and ft not in ("", "none") else ""
    return (f'<div class="sk-card"><div class="sk-h">Answer</div><div class="sk-verdict">'
            f'<div><div class="sk-muted">Verdict</div><span class="sk-vlabel {cls}">{esc(label)}</span>{fault}</div>'
            f'{value}{conf_html}{bench}<div class="sk-muted" style="margin-left:auto">{esc(meta)}</div></div>'
            f'<div class="sk-explain">{esc(a.get("explanation", ""))}</div></div>')


# ------------------------------------------------------------------ gates, critic, ledger
def gate_rejections(trace):
    """Each answer the gates sent back, with its reasons as a list."""
    rej = trace.get("rejections") or []
    if not rej:
        return '<div class="sk-muted">Every submitted answer passed the gates the first time.</div>'
    blocks = []
    for k, r in enumerate(rej, 1):
        items = []
        for p in str(r).split(" | "):
            p = p.strip()
            if not p or p.startswith(("Address each objection", "suggested check:")):
                continue
            if p.startswith("skeptic review rejected the answer"):
                p = "The skeptic critic rejected it (its objections are below)."
            items.append(f"<li>{esc(p, 400)}</li>")
        blocks.append(f'<div style="margin-bottom:.6rem"><span class="sk-pill bad">ATTEMPT {k} SENT BACK</span>'
                      f'<ul class="sk-list">{"".join(items)}</ul></div>')
    return "".join(blocks)


def critic_review(trace):
    revs = trace.get("skeptic_reviews") or []
    if not revs:
        return '<div class="sk-muted">No critic review in this run (configuration without the critic, or no answer reached it).</div>'
    out = []
    for rv in revs:
        dec = str(rv.get("decision", "?"))
        note = ""
        objections = rv.get("objections", [])
        if rv.get("parse_error") and rv.get("salvaged"):
            note = '<div class="sk-muted">The reply was cut off; its visible decision was kept.</div>'
        elif rv.get("parse_error"):
            # runs recorded before the 22 Nov fix: show what the cut-off reply actually said
            seen = harness.salvage_review(rv["parse_error"])
            said = f' Its visible text said <b>{esc(seen["decision"].upper())}</b>.' if seen["salvaged"] else ""
            note = (f'<div class="sk-muted">The reply was cut off and, before the 22 Nov fix, counted as accept.{said}</div>')
            objections = objections or seen["objections"]
        objs = "".join(f"<li>{esc(o, 500)}</li>" for o in objections)
        check = (f'<div class="sk-muted" style="margin-top:.4rem"><b>Suggested check:</b> {esc(rv["suggested_check"], 400)}</div>'
                 if rv.get("suggested_check") else "")
        out.append(f'<div><span class="sk-pill {"bad" if dec == "reject" else "good"}">{esc(dec.upper())}</span>{note}'
                   f'<ol class="sk-list">{objs}</ol>{check}</div>')
    return "".join(out)


def hypotheses(trace):
    led = trace.get("ledger") or []
    if not led:
        return '<div class="sk-muted">No hypotheses were written in this run.</div>'
    cls = {"supported": "good", "refuted": "bad", "open": "info", "untestable": "warn"}
    rows = []
    for h in led:
        ev = ", ".join(h.get("evidence") or [])
        rows.append(f'<div class="sk-hyp"><span class="sk-pill {cls.get(h.get("status"), "info")}">'
                    f'{esc(h.get("id"))} · {esc(str(h.get("status", "")).upper())}</span>'
                    f'<div style="color:#fff;margin-top:.3rem">{esc(h.get("statement"), 300)}</div>'
                    f'<div class="sk-muted">Test: {esc(h.get("test"), 200)}{" · evidence " + esc(ev) if ev else ""}</div></div>')
    return "".join(rows)


# ------------------------------------------------------------------ page furniture
def hero(well_label, model):
    return (f'<div class="sk-kicker">CSC 7700 · falsification-first agent</div><div class="sk-title">SKEPTIC</div>'
            f'<div class="sk-tag">Ask a question about a well. Skeptic gathers every record, tests rival explanations '
            f'against physics, and abstains when the data cannot decide.</div>'
            f'<div class="sk-badges"><span class="sk-badge">{esc(well_label)}</span><span class="sk-badge">{esc(model)}</span>'
            f'<span class="sk-badge">25 tools · 6 gates</span></div>')


def card(title, body):
    return f'<div class="sk-card"><div class="sk-h">{esc(title)}</div>{body}</div>'


INTRO = card("How it works", """<div class="sk-step-intro">
<div><div class="sk-num">1</div><b style="color:#fff">Ask</b><div class="sk-muted">Type a question or pick an example. Optionally sabotage the data in the sidebar.</div></div>
<div><div class="sk-num">2</div><b style="color:#fff">Watch it check</b><div class="sk-muted">Each tool call appears as it runs: records, data checks, physics, hypotheses.</div></div>
<div><div class="sk-num">3</div><b style="color:#fff">Read the verdict</b><div class="sk-muted">Answer, abstain or fault found, with the gates that sent drafts back and the critic's objections.</div></div>
</div>""")
