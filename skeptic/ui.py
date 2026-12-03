"""HTML pieces for the Streamlit demo (app.py): the answer card, the investigation timeline, the gates
that sent answers back, the skeptic critic's review and the hypothesis ledger.

Everything shown comes from a run's trace, the dict that harness.run returns. The fields used here:
  answer           the final answer: verdict, value, unit, confidence, explanation, evidence
  calls            every tool call: id (c1, c2, ...), name, args, text (the result), guard_hits
  rejections       why each rejected answer was sent back (reasons joined by " | ")
  skeptic_reviews  the critic's replies: decision, objections, suggested_check
  ledger           the hypotheses: id, statement, test, status, evidence

Tool output can contain document text, including planted instructions, so every string is
HTML-escaped (escape_html) before it goes on the page. The functions are pure (trace in, HTML string
out), which keeps app.py to layout and lets tests/test_ui.py check them without a browser.
"""
import html
import json
from datetime import datetime

from .agent import harness

# ------------------------------------------------------------------ vocabulary
# Tool name -> its group (the coloured tag on each timeline row).
TOOL_GROUP = {**{t: "evidence" for t in harness.EVIDENCE_TOOLS}, **{t: "check" for t in harness.CHECK_TOOLS},
              **{t: "physics" for t in harness.PHYSICS_TOOLS}, **{t: "ledger" for t in harness.LEDGER_TOOLS},
              "submit_answer": "answer"}

# Tool name -> plain-English label for the timeline.
TOOL_LABEL = {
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

# Answer verdict -> (big label on the answer card, colour class).
VERDICT_STYLE = {"answer": ("ANSWER", "good"), "no_fault": ("NO FAULT", "good"), "fault_found": ("FAULT FOUND", "bad"),
                 "abstain": ("ABSTAIN", "warn"), "unexplained": ("UNEXPLAINED", "info")}

# Tool results whose verdict is reassuring (shown green); any other verdict is shown amber.
GOOD_VERDICTS = ("identifiable", "consistent with friction", "not stuck", "aligned", "consistent")

# Arguments holding long free text: left out of the one-line summary of a call.
LONG_TEXT_ARGS = {"explanation", "statement", "predicts", "test", "note", "evidence", "text", "cause", "wrong_source", "quantity"}

# Colours: LSU purple background, gold accent. Class names start with sk- so they never clash with Streamlit's.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
/* page: font, hidden Streamlit chrome, background */
html, body, [class*="css"], .stMarkdown, .stTextArea textarea, .stSelectbox, .stButton button { font-family: 'Inter', sans-serif; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #1D1233 0%, #120B20 100%); border-right: 1px solid #2E2248; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #2A1A4A 0%, #120B20 55%, #0B0714 100%); }
.stButton button[kind="primary"] { background: #FDD023; color: #1A1130; border: 0; font-weight: 700; }
.stButton button[kind="primary"]:hover { background: #FFE15A; color: #1A1130; }
/* page header */
.sk-kicker { color: #FDD023; font-weight: 700; letter-spacing: .22em; font-size: .78rem; text-transform: uppercase; }
.sk-title { font-size: 3.1rem; font-weight: 800; letter-spacing: .04em; color: #fff; margin: .1rem 0 .2rem 0;
            text-shadow: 0 0 28px rgba(253, 208, 35, .25); }
.sk-tag { color: #CFC3EA; font-size: 1.05rem; max-width: 760px; }
.sk-badges { margin-top: .7rem; }
.sk-badge { display: inline-block; padding: .18rem .65rem; margin: 0 .4rem .3rem 0; border-radius: 999px; font-size: .78rem;
            border: 1px solid #3A2C5A; color: #CFC3EA; background: #1A1130; }
/* cards (titled panels) */
.sk-card { background: rgba(26, 17, 48, .92); border: 1px solid #3A2C5A; border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: 1rem; }
.sk-h { color: #FDD023; font-weight: 700; letter-spacing: .16em; font-size: .75rem; text-transform: uppercase; margin: .2rem 0 .7rem 0; }
.sk-muted { color: #A89CC8; font-size: .86rem; }
/* answer card */
.sk-verdict { display: flex; gap: 2rem; align-items: center; flex-wrap: wrap; }
.sk-vlabel { font-size: 2.2rem; font-weight: 800; letter-spacing: .06em; }
.sk-vvalue { font-size: 2.2rem; font-weight: 700; color: #fff; }
.sk-vunit { font-size: 1rem; color: #A89CC8; margin-left: .3rem; }
.good { color: #3DDC97; } .bad { color: #FF6B5E; } .warn { color: #F5B83D; } .info { color: #C9A7FF; }
.sk-conf { width: 180px; height: 8px; background: #2E2248; border-radius: 99px; overflow: hidden; margin-top: .35rem; }
.sk-conf > div { height: 100%; background: linear-gradient(90deg, #BA8A00, #FDD023); }
.sk-explain { color: #F3EEFB; font-size: 1rem; line-height: 1.55; margin-top: .9rem; }
/* timeline rows: call id | tool group | label, result and arguments */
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
/* lists, pills, hypotheses, the how-it-works panel */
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


# ------------------------------------------------------------------ small helpers
def escape_html(value, max_chars=None):
    """Text made safe for the page (no markup can run), cut to max_chars with an ellipsis."""
    text = "" if value is None else str(value)
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars - 1] + "…"
    return html.escape(text)


def tool_output(call):
    """A tool call's result as a dict. The injection guard's appended note, if any, is dropped."""
    try:
        return json.loads(str(call.get("text", "")).split(" [GUARD:")[0])
    except (json.JSONDecodeError, TypeError):
        return {}


def short_time(timestamp):
    """'2020-12-13 00:00' -> '13 Dec 00:00' (anything else is returned unchanged)."""
    try:
        t = datetime.fromisoformat(str(timestamp).replace("T", " "))
        return f"{t.day} {t:%b %H:%M}"
    except ValueError:
        return str(timestamp)


def card(title, body_html):
    """A titled panel. body_html must already be escaped."""
    return f'<div class="sk-card"><div class="sk-h">{escape_html(title)}</div>{body_html}</div>'


# ------------------------------------------------------------------ the timeline (one row per tool call)
def describe_arguments(tool_name, args):
    """The arguments that matter, as one short line, e.g. '13 Dec 00:00 → 20 Dec 00:00 · direction POOH'."""
    args = dict(args or {})
    if tool_name == "submit_answer":
        parts = [args.get("verdict", "?")]
        if args.get("value") is not None:
            parts.append(f"value {args['value']}")
        if args.get("confidence") is not None:
            parts.append(f"confidence {args['confidence']}")
        return " · ".join(map(str, parts))
    if tool_name == "add_hypothesis":
        return args.get("statement", "")
    if tool_name == "update_hypothesis":
        evidence = f" · evidence {args['evidence']}" if args.get("evidence") else ""
        return f"{args.get('id', '?')} → {args.get('status', '?')}{evidence}"
    parts = []
    if args.get("start") or args.get("end"):                 # a time window, shown as dates
        parts.append(f"{short_time(args.pop('start', '…'))} → {short_time(args.pop('end', '…'))}")
    if "query" in args:                                       # a text search
        parts.append(f"“{args.pop('query')}”")
    parts += [f"{k} {v}" for k, v in args.items() if k not in LONG_TEXT_ARGS and v not in (None, "")]
    return " · ".join(parts)


def describe_result(call):
    """What came back from a tool call, in a few words, with its colour: (text, css class)."""
    out = tool_output(call)
    if call.get("guard_hits"):
        return "instruction-like text found: treated as data", "warn"
    if "error" in out:
        return f"error: {out['error']}", "bad"
    name = call.get("name")
    if name == "submit_answer":
        return ("accepted", "good") if out.get("accepted") else ("sent back by the gates", "bad")
    verdict = call.get("verdict") or out.get("verdict")      # checks and physics tools return a verdict
    if verdict:
        return verdict, "good" if verdict in GOOD_VERDICTS else "warn"
    if name == "friction_by_trip":
        frictions = [trip["mu_open"] for trip in out.get("trips", [])]
        summary = f"{len(frictions)} trips, friction {min(frictions):.2f}–{max(frictions):.2f}" if frictions else "no trips"
        return summary, "info"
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


def timeline_row(call):
    """One tool call: its id, its group tag, its label with the result, and its arguments underneath."""
    name = call.get("name", "?")
    result, css_class = describe_result(call)
    group = TOOL_GROUP.get(name, "answer")
    return (f'<div class="sk-step"><div class="sk-id">{escape_html(call.get("id"))}</div>'
            f'<div class="sk-cat {group}">{TOOL_GROUP.get(name, "tool").upper()}</div>'
            f'<div><div class="sk-top"><span class="sk-tool">{escape_html(TOOL_LABEL.get(name, name))}</span>'
            f'<span class="sk-res {css_class}">{escape_html(result, 90)}</span></div>'
            f'<div class="sk-args">{escape_html(describe_arguments(name, call.get("args")), 140)}</div></div></div>')


def timeline(calls):
    """Every tool call of a run, in order. Also drawn live while the agent works (app.py)."""
    if not calls:
        return '<div class="sk-muted">Waiting for the first tool call…</div>'
    return "".join(timeline_row(c) for c in calls)


# ------------------------------------------------------------------ the answer card
def answer_card(trace, score=None):
    """Verdict, value, confidence bar, run cost and the explanation. `score` (benchmark runs only)
    adds a CORRECT / WRONG pill from the answer key."""
    answer = trace.get("answer") or {}
    label, css_class = VERDICT_STYLE.get(answer.get("verdict"), (str(answer.get("verdict", "none")).upper(), "info"))
    if answer.get("fallback"):                       # the harness abstained because nothing passed the gates
        label = "ABSTAIN · NO ANSWER PASSED THE GATES"

    value_html = ""
    if answer.get("value") is not None:
        unit = "" if str(answer.get("unit", "")).lower() in ("", "dimensionless", "none", "-") else answer.get("unit")
        value_html = (f'<div><div class="sk-muted">Value</div><span class="sk-vvalue">{escape_html(answer["value"])}</span>'
                      f'<span class="sk-vunit">{escape_html(unit)}</span></div>')

    confidence = answer.get("confidence")
    confidence_html = ""
    if isinstance(confidence, (int, float)):
        bar_width = max(0, min(1, confidence)) * 100
        confidence_html = (f'<div><div class="sk-muted">Confidence {confidence:.0%}</div>'
                           f'<div class="sk-conf"><div style="width:{bar_width:.0f}%"></div></div></div>')

    run_facts = (f'{trace.get("n_calls", len(trace.get("calls", [])))} tool calls · {trace.get("steps", "?")} steps · '
                 f'{trace.get("seconds", "?")} s · ${trace.get("usage", {}).get("cost_usd", 0):.4f}')

    score_html = ""
    if score is not None:
        correct = score.get("correct")
        score_html = (f'<div><div class="sk-muted">Benchmark key</div><span class="sk-pill {"good" if correct else "bad"}">'
                      f'{"CORRECT" if correct else "WRONG"}</span> <span class="sk-muted">{escape_html(score.get("reason"), 120)}</span></div>')

    fault_type = str(answer.get("fault_type") or "")
    fault_html = (f' <span class="sk-muted">· {escape_html(fault_type.replace("_", " "))}</span>'
                  if answer.get("verdict") == "fault_found" and fault_type not in ("", "none") else "")

    return (f'<div class="sk-card"><div class="sk-h">Answer</div><div class="sk-verdict">'
            f'<div><div class="sk-muted">Verdict</div><span class="sk-vlabel {css_class}">{escape_html(label)}</span>{fault_html}</div>'
            f'{value_html}{confidence_html}{score_html}<div class="sk-muted" style="margin-left:auto">{escape_html(run_facts)}</div></div>'
            f'<div class="sk-explain">{escape_html(answer.get("explanation", ""))}</div></div>')


# ------------------------------------------------------------------ gates, critic, ledger
def gate_rejections(trace):
    """Each answer the gates sent back, with its reasons as a list."""
    rejections = trace.get("rejections") or []
    if not rejections:
        return '<div class="sk-muted">Every submitted answer passed the gates the first time.</div>'
    blocks = []
    for attempt, rejection in enumerate(rejections, 1):
        reasons = []
        for reason in str(rejection).split(" | "):
            reason = reason.strip()
            if not reason or reason.startswith(("Address each objection", "suggested check:")):
                continue                              # instructions to the model, not reasons
            if reason.startswith("skeptic review rejected the answer"):
                reason = "The skeptic critic rejected it (its objections are below)."
            reasons.append(f"<li>{escape_html(reason, 400)}</li>")
        blocks.append(f'<div style="margin-bottom:.6rem"><span class="sk-pill bad">ATTEMPT {attempt} SENT BACK</span>'
                      f'<ul class="sk-list">{"".join(reasons)}</ul></div>')
    return "".join(blocks)


def critic_review(trace):
    """The critic's decision (ACCEPT / REJECT), its numbered objections and its suggested check."""
    reviews = trace.get("skeptic_reviews") or []
    if not reviews:
        return '<div class="sk-muted">No critic review in this run (configuration without the critic, or no answer reached it).</div>'
    blocks = []
    for review in reviews:
        decision = str(review.get("decision", "?"))
        objections = review.get("objections", [])
        note = ""
        if review.get("parse_error") and review.get("salvaged"):
            note = '<div class="sk-muted">The reply was cut off; its visible decision was kept.</div>'
        elif review.get("parse_error"):
            # Runs recorded before the 22 Nov fix: show what the cut-off reply actually said.
            seen = harness.salvage_review(review["parse_error"])
            said = f' Its visible text said <b>{escape_html(seen["decision"].upper())}</b>.' if seen["salvaged"] else ""
            note = f'<div class="sk-muted">The reply was cut off and, before the 22 Nov fix, counted as accept.{said}</div>'
            objections = objections or seen["objections"]
        objection_items = "".join(f"<li>{escape_html(o, 500)}</li>" for o in objections)
        suggested = (f'<div class="sk-muted" style="margin-top:.4rem"><b>Suggested check:</b> '
                     f'{escape_html(review["suggested_check"], 400)}</div>' if review.get("suggested_check") else "")
        blocks.append(f'<div><span class="sk-pill {"bad" if decision == "reject" else "good"}">{escape_html(decision.upper())}</span>'
                      f'{note}<ol class="sk-list">{objection_items}</ol>{suggested}</div>')
    return "".join(blocks)


def hypotheses(trace):
    """The ledger: each hypothesis with its status (supported / refuted / open / untestable), its test
    and the tool calls cited as evidence."""
    ledger = trace.get("ledger") or []
    if not ledger:
        return '<div class="sk-muted">No hypotheses were written in this run.</div>'
    status_colour = {"supported": "good", "refuted": "bad", "open": "info", "untestable": "warn"}
    rows = []
    for hypothesis in ledger:
        evidence = ", ".join(hypothesis.get("evidence") or [])
        evidence_html = " · evidence " + escape_html(evidence) if evidence else ""
        rows.append(f'<div class="sk-hyp"><span class="sk-pill {status_colour.get(hypothesis.get("status"), "info")}">'
                    f'{escape_html(hypothesis.get("id"))} · {escape_html(str(hypothesis.get("status", "")).upper())}</span>'
                    f'<div style="color:#fff;margin-top:.3rem">{escape_html(hypothesis.get("statement"), 300)}</div>'
                    f'<div class="sk-muted">Test: {escape_html(hypothesis.get("test"), 200)}{evidence_html}</div></div>')
    return "".join(rows)


# ------------------------------------------------------------------ page furniture
def page_header(well_label, model):
    """The SKEPTIC title, the one-line pitch and badges for the well and the model."""
    return (f'<div class="sk-kicker">CSC 7700 · falsification-first agent</div><div class="sk-title">SKEPTIC</div>'
            f'<div class="sk-tag">Ask a question about a well. Skeptic gathers every record, tests rival explanations '
            f'against physics, and abstains when the data cannot decide.</div>'
            f'<div class="sk-badges"><span class="sk-badge">{escape_html(well_label)}</span>'
            f'<span class="sk-badge">{escape_html(model)}</span><span class="sk-badge">25 tools · 6 gates</span></div>')


# Shown before the first run.
HOW_IT_WORKS = card("How it works", """<div class="sk-step-intro">
<div><div class="sk-num">1</div><b style="color:#fff">Ask</b><div class="sk-muted">Type a question or pick an example. Optionally sabotage the data in the sidebar.</div></div>
<div><div class="sk-num">2</div><b style="color:#fff">Watch it check</b><div class="sk-muted">Each tool call appears as it runs: records, data checks, physics, hypotheses.</div></div>
<div><div class="sk-num">3</div><b style="color:#fff">Read the verdict</b><div class="sk-muted">Answer, abstain or fault found, with the gates that sent drafts back and the critic's objections.</div></div>
</div>""")
