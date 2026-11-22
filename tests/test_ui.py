"""The demo's HTML pieces (skeptic/ui.py): readable summaries of a real trace, and no raw HTML from documents."""
import gzip
import json

from skeptic import config, ui


def demo_trace(i=1):
    """The committed live run on the 13-20 Dec deep trips (i=1) or the 26-29 Dec logging trips (i=0)."""
    with gzip.open(config.ROOT / "results" / "demo" / "traces.jsonl.gz", "rt") as f:
        return json.loads(f.readlines()[i])["trace"]


def test_timeline_reads_like_steps():
    html = ui.timeline(demo_trace()["calls"])
    assert "Hook-load physics check" in html and "consistent with friction" in html
    assert "13 Dec 00:00" in html                                     # windows shown as dates, not raw ISO strings
    assert "sent back by the gates" in html and "accepted" in html


def test_gate_rejections_list_each_attempt():
    html = ui.gate_rejections(demo_trace())
    assert html.count("SENT BACK") == 2 and "appear in no tool result" in html


def test_answer_card_shows_verdict_value_and_confidence():
    html = ui.answer_card(demo_trace(), score=dict(correct=True, reason=""))
    assert "ANSWER" in html and "0.35" in html and "Confidence 70%" in html and "CORRECT" in html
    assert "ABSTAIN" in ui.answer_card(demo_trace(0))


def test_document_text_is_escaped():
    """A planted instruction may carry markup; it must show as text, never run as HTML."""
    call = dict(id="c1", name="search_text", args=dict(query="<script>alert(1)</script>"), text="{}")
    html = ui.timeline([call])
    assert "<script>" not in html and "&lt;script&gt;" in html
    tr = dict(answer=dict(verdict="abstain", explanation="<img src=x onerror=alert(1)>"), calls=[])
    assert "<img" not in ui.answer_card(tr)
