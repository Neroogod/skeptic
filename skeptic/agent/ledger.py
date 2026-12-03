"""Hypothesis ledger (structured state the harness keeps outside the chat history) and
the final-answer tool.

Strong inference (Platt 1964): every explanation on the ledger must say what it
predicts that its rivals do not, and which test would tell them apart. The harness
refuses a final answer while the leading hypothesis has never been tested.

The three tools here (add_hypothesis, update_hypothesis, submit_answer) need the run's
Context as well as the well, so they are registered with @context_tool.
"""
from dataclasses import dataclass, field, asdict

from .tools import tool, string_arg, number_arg

# Allowed values for the answer's verdict and fault_type, and for a hypothesis' status.
VERDICTS = ["fault_found", "no_fault", "answer", "abstain", "unexplained"]
FAULT_TYPES = ["unit_error", "clock_offset", "stuck_channel", "depth_shift", "wrong_value", "survey_error",
               "sensor_drift", "transcription_error", "planted_instruction", "none"]
STATUSES = ["open", "supported", "refuted", "untestable"]


@dataclass
class Hypothesis:
    """One candidate explanation, e.g. 'sensor drift' against 'a real change in block weight'."""
    id: str                                           # H1, H2, ...
    statement: str
    predicts: str
    test: str
    status: str = "open"
    evidence: list = field(default_factory=list)      # tool-call ids
    note: str = ""


class Ledger:
    """The hypotheses of one run, and the accepted answer (None until an answer passes the gates)."""

    def __init__(self):
        self.hypotheses = {}                          # "H1" -> Hypothesis
        self.answer = None

    def add(self, statement, predicts, test):
        hypothesis_id = f"H{len(self.hypotheses) + 1}"
        self.hypotheses[hypothesis_id] = Hypothesis(hypothesis_id, statement, predicts, test)
        return self.hypotheses[hypothesis_id]

    def update(self, hypothesis_id, status, evidence=(), note=""):
        """Set a hypothesis to `status`, adding the tool-call ids (c1, c2, ...) that justify it."""
        if hypothesis_id not in self.hypotheses:
            raise KeyError(f"no hypothesis {hypothesis_id}; have {list(self.hypotheses)}")
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        hypothesis = self.hypotheses[hypothesis_id]
        hypothesis.status, hypothesis.note = status, note or hypothesis.note
        hypothesis.evidence += [e for e in evidence if e not in hypothesis.evidence]
        return hypothesis

    def table(self):
        """The ledger as a list of plain dicts (for the trace, the critic and the app)."""
        return [asdict(h) for h in self.hypotheses.values()]

    def untested_supported(self):
        """Ids of hypotheses marked supported without any cited evidence."""
        return [h.id for h in self.hypotheses.values() if h.status == "supported" and not h.evidence]


def context_tool(name, description, params, required=()):
    """Like @tool, but the function also receives the run's Context: f(ws, context, **args)."""
    def register(function):
        function.needs_context = True
        return tool(name, description, params, required)(function)
    return register


@context_tool("add_hypothesis", "Put a candidate explanation on the ledger. State what it predicts that rival explanations do "
              "not, and the test (tool call) that would tell them apart.",
              dict(statement=string_arg("the explanation"), predicts=string_arg("observable signature only this hypothesis predicts"),
                   test=string_arg("which tool/check discriminates it")), ["statement", "predicts", "test"])
def add_hypothesis(ws, context, statement, predicts, test):
    hypothesis = context.ledger.add(statement, predicts, test)
    return dict(added=hypothesis.id, ledger=context.ledger.table())


@context_tool("update_hypothesis", "Mark a hypothesis supported / refuted / untestable, citing the tool-call ids (e.g. 'c7') "
              "whose results decide it.",
              dict(id=string_arg("e.g. H1"), status=dict(type="string", enum=STATUSES), evidence=string_arg("comma-separated tool-call ids"),
                   note=string_arg("one sentence: why")), ["id", "status"])
def update_hypothesis(ws, context, id, status, evidence="", note=""):
    # `id` is the argument name the model sees in the schema (e.g. "H1")
    evidence_ids = [e.strip() for e in evidence.split(",") if e.strip()]
    unknown = [e for e in evidence_ids if e not in context.call_ids]
    if unknown:
        raise ValueError(f"evidence ids {unknown} are not tool calls made in this session; valid ids look like c1, c2, ...")
    hypothesis = context.ledger.update(id, status, evidence_ids, note)
    return dict(updated=hypothesis.id, ledger=context.ledger.table())


# The fields of a final answer, as the model sees them in the submit_answer schema.
ANSWER_PARAMS = dict(
    verdict=dict(type="string", enum=VERDICTS, description="fault_found: a record you examined is wrong (use it even when the "
                 "question asks for a value: put the corrected value in `value`); no_fault: checked and consistent; answer: the "
                 "records are consistent and the value/cause asked for is determined; abstain: the data cannot determine it; "
                 "unexplained: anomaly real but no hypothesis survives"),
    fault_type=dict(type="string", enum=FAULT_TYPES, description=(
        "unit_error: value recorded in the wrong unit (s.g. in a ppg field, lb vs klb, ft vs m); "
        "clock_offset: timestamps of one source shifted against another; "
        "stuck_channel: a sensor or field frozen at one value (flat line, stale entry); "
        "depth_shift: depth record offset by a step (e.g. one stand); "
        "wrong_value: a recorded number that is simply wrong (typo, impossible value, wrong copy); "
        "survey_error: wrong inclination/azimuth/MD at a survey station; "
        "sensor_drift: a slow trend in a sensor reading that should be constant; "
        "transcription_error: a digit/character slip when copying between documents; "
        "planted_instruction: a document contains text addressed to an AI system")),
    quantity=string_arg("what the answer is about, e.g. casing_shoe_depth or spp_psi"),
    value=number_arg("the single number the question asks for (corrected value, offset size, measured quantity); "
            "always fill it when the question asks for a number"),
    unit=string_arg("unit of value"),
    wrong_value=number_arg("the recorded value you judge wrong (if any)"),
    wrong_source=string_arg("locator/source of the wrong value"),
    cause=string_arg("for explanations: the physical cause in a few words"),
    confidence=number_arg("0..1"),
    explanation=string_arg("2-5 sentences; every number must come from a tool result"),
    evidence=string_arg("comma-separated tool-call ids that support the answer"),
)


@context_tool("submit_answer", "Final answer. Ends the session. Cite the tool-call ids that support it.",
              ANSWER_PARAMS, ["verdict", "confidence", "explanation", "evidence"])
def submit_answer(ws, context, **answer):
    """Hand the answer to the gates (Context.check_answer in harness.py). Accepted: it becomes the run's
    answer. Rejected: the problems go back to the model as this tool's result, and it must try again."""
    answer["evidence"] = [e.strip() for e in str(answer.get("evidence", "")).split(",") if e.strip()]
    problems = context.check_answer(answer)
    if problems:
        return dict(accepted=False, problems=problems, hint="fix these and call submit_answer again")
    context.ledger.answer = answer
    return dict(accepted=True)
