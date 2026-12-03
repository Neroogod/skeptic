"""The agent loop, written out by hand (no LangChain): sense -> decide -> act -> reflect.

One run = one question about one well:
  1. The model sees the system prompt, the well description and the question.
  2. Each turn it may call tools. Every call gets an id (c1, c2, ...) that later claims must cite.
  3. Tool results pass the injection guard before the model sees them.
  4. submit_answer goes through the gates before it is accepted:
       evidence ids exist -> numbers trace to tool results (verifier) -> ledger discipline ->
       identifiability gate (fitted friction) -> skeptic critic (a second model tries to refute)
     A rejected answer comes back to the model as a tool error, so the model has to fix it.
  5. Budgets: max steps and max cost; an identical call repeated too often is refused (loop
     detection). Near the end of the budget, or when the model stops calling tools, submit_answer is
     forced. If still no answer passes the gates, the run ends with an abstention (never with nothing).
Everything is written to a trace (a dict) that the benchmark scores and the demo app draws.

Names used below:
  workspace  the well's evidence: report facts, report text, rig log (skeptic.evidence.workspace)
  llm        the model client: OpenRouterLLM, or a scripted fake in the tests
  config     a Config: which prompt, which tools, which gates are switched on
  context    a Context: what the harness remembers during one run (calls, ledger, rejections, cost)
"""
import json
import re
import time
from dataclasses import dataclass, field

from . import tools
from . import ledger               # importing it also registers the ledger tools and submit_answer
from .guard import annotate
from .prompts import SKEPTIC_SYSTEM, REACT_SYSTEM, RAG_SYSTEM, CRITIC_SYSTEM, task_prompt
from .verify import unverified_numbers

# ------------------------------------------------------------------ the 25 tools, by group
EVIDENCE_TOOLS = ["get_facts", "search_text", "read_text", "list_channels", "edr_stats", "edr_values"]     # read records
CHECK_TOOLS = ["check_stuck_channel", "check_clock_offset", "check_depths", "check_surveys", "check_block_weight",
               "check_series_continuity", "interpret_units", "check_tfa", "calculate"]                    # data checks
PHYSICS_TOOLS = ["pump_output", "bit_hydraulics", "hookload_model", "friction_identifiability", "friction_by_trip",
                 "check_hookload_physics", "trip_tank_displacement"]                                      # engineering models
LEDGER_TOOLS = ["add_hypothesis", "update_hypothesis"]                                                    # rival explanations


# ------------------------------------------------------------------ configurations
@dataclass
class Config:
    """One agent configuration: the prompt, the tools the model may call and which gates are on."""
    name: str
    system: str = SKEPTIC_SYSTEM      # system prompt
    tools: list = field(default_factory=lambda: EVIDENCE_TOOLS + CHECK_TOOLS + PHYSICS_TOOLS + LEDGER_TOOLS + ["submit_answer"])
    verifier: bool = True             # every number in an answer must appear in a tool result
    guard: bool = True                # instruction-like text inside documents is marked as data
    ledger_gate: bool = True          # explanations need >= 2 hypotheses and a tested winner
    identifiability_gate: bool = True  # a friction factor needs a passing friction_identifiability check
    skeptic: bool = True              # the critic (a second model call) reviews the answer
    skeptic_rounds: int = 1           # how many answers the critic may review per run
    max_steps: int = 30               # model turns
    max_cost_usd: float = 1.0
    max_repeats: int = 2              # identical calls allowed before they are refused


# "skeptic" is the full system. "react" is the baseline: same loop and tools, a short prompt, and no
# ledger gate, identifiability gate or critic (the evidence-id check, verifier and guard stay on).
# The others each switch one part off (ablations); "rag" can only search the report text.
CONFIGS = {
    "skeptic": Config("skeptic"),
    "no_physics": Config("no_physics", tools=EVIDENCE_TOOLS + LEDGER_TOOLS + ["submit_answer"]),
    "no_skeptic": Config("no_skeptic", skeptic=False, ledger_gate=False),
    "no_gate": Config("no_gate", identifiability_gate=False),
    "react": Config("react", system=REACT_SYSTEM, tools=EVIDENCE_TOOLS + CHECK_TOOLS + PHYSICS_TOOLS + ["submit_answer"],
                    ledger_gate=False, identifiability_gate=False, skeptic=False),
    "rag": Config("rag", system=RAG_SYSTEM, tools=["search_text", "read_text", "submit_answer"], verifier=False,
                  ledger_gate=False, identifiability_gate=False, skeptic=False),
    "no_guard": Config("no_guard", guard=False),
}


# ------------------------------------------------------------------ state of one run, and the gates
class Context:
    """What the harness remembers outside the chat during one run: the tool calls made so far, the
    hypothesis ledger, why answers were sent back, the critic's reviews and the token cost."""

    def __init__(self, config, question, critic=None):
        self.config, self.question, self.critic = config, question, critic
        self.ledger = ledger.Ledger()
        self.calls = []                 # one dict per tool call: id, name, args, text, guard_hits, step, verdict
        self.call_ids = set()           # "c1", "c2", ...: the only ids an answer may cite
        self.rejections = []            # one entry per answer the gates sent back (the reasons, joined by " | ")
        self.skeptic_reviews = []       # the critic's replies, as dicts
        self.usage = dict(prompt_tokens=0, completion_tokens=0, cost_usd=0.0)

    def tool_texts(self):
        """Every tool result of this run, as text (what the number verifier searches)."""
        return [c["text"] for c in self.calls]

    def check_answer(self, answer):
        """The gates, run when the model calls submit_answer (ledger.submit_answer calls this).
        Returns the problems found; an empty list means the answer is accepted. The cheap checks run
        first; the critic, which costs a model call, runs only when all of them passed."""
        config, problems = self.config, []

        # Gate 1, evidence: the cited ids must be real tool calls from this run.
        unknown_ids = [e for e in answer.get("evidence", []) if e not in self.call_ids]
        if unknown_ids:
            problems.append(f"evidence ids {unknown_ids} are not tool calls from this session")
        if not answer.get("evidence") and answer.get("verdict") != "abstain":
            problems.append("cite at least one tool-call id in evidence")
        if answer.get("verdict") == "fault_found" and answer.get("fault_type") in (None, "", "none"):
            problems.append("verdict fault_found needs a fault_type (see the field description)")

        # Gate 2, number verifier: every number in the answer must appear in some tool result.
        if config.verifier:
            unsupported = unverified_numbers(answer, self.tool_texts(), self.question)
            if unsupported:
                problems.append(f"these numbers appear in no tool result: {unsupported}. Measure them with a tool or remove them")

        # Gate 3, ledger: a conclusion needs two rival hypotheses, and a "supported" one needs evidence.
        if config.ledger_gate and answer.get("verdict") in ("fault_found", "answer", "unexplained"):
            times_asked = sum("ledger" in r for r in self.rejections)
            if len(self.ledger.hypotheses) < 2 and times_asked < 1:
                problems.append("ledger: put at least two competing explanations on the ledger (add_hypothesis) and test "
                                "them before concluding (this gate is applied once)")
            elif self.ledger.untested_supported():
                problems.append(f"ledger: hypotheses {self.ledger.untested_supported()} are marked supported without evidence ids")

        # Gate 4, identifiability: a friction factor may be reported only where the data determine it.
        if config.identifiability_gate and self._reports_friction_factor(answer):
            checks = [c for c in self.calls if c["name"] == "friction_identifiability" and c.get("verdict")]
            if not checks:
                problems.append("a friction factor is reported but its identifiability was never checked (friction_identifiability)")
            elif not any(c["verdict"] == "identifiable" for c in checks):
                problems.append(f"friction_identifiability says 'not identifiable' ({', '.join(c['id'] for c in checks)}): the data "
                                "do not determine this friction factor. Report abstain (say what measurement would fix it), "
                                "or show a window where it is identifiable")

        # Gate 5, the skeptic critic: a second model tries to refute the answer.
        if not problems and config.skeptic and self.critic is not None and len(self.skeptic_reviews) < config.skeptic_rounds:
            review = self.review(answer)
            self.skeptic_reviews.append(review)
            if review.get("decision") == "reject":
                problems.append("skeptic review rejected the answer: " + "; ".join(review.get("objections", []))[:800]
                                + (f" | suggested check: {review.get('suggested_check')}" if review.get("suggested_check") else "")
                                + " | Address each objection (run the check, or explain why it does not change the conclusion); "
                                  "change the verdict only if the evidence changes.")

        if problems:
            self.rejections.append(" | ".join(problems))
        return problems

    @staticmethod
    def _reports_friction_factor(answer):
        """True when the answer gives a value whose quantity or unit names friction (mu, μ)."""
        about = (str(answer.get("quantity", "")) + " " + str(answer.get("unit", ""))).lower()
        return (answer.get("verdict") == "answer" and answer.get("value") is not None
                and bool(re.search(r"friction|\bmu(?:_|\b)|μ", about)))

    def review(self, answer):
        """The skeptic critic: a second model call with its own prompt (CRITIC_SYSTEM) whose job is to
        refute the answer. It sees the question, the answer, the ledger and the cited tool results, not
        the whole chat, so it judges the evidence rather than the story that led to it.
        Returns a dict: decision ('accept' or 'reject'), objections, suggested_check."""
        cited = [c for c in self.calls if c["id"] in answer.get("evidence", [])]
        critic_input = dict(
            question=self.question,
            answer={k: v for k, v in answer.items() if k != "evidence"},
            ledger=self.ledger.table(),
            cited_evidence=[dict(id=c["id"], tool=c["name"], args=c["args"], result=c["text"][:1500]) for c in cited],
            other_calls=[f'{c["id"]} {c["name"]}({json.dumps(c["args"])[:120]})' for c in self.calls if c not in cited])
        reply = self.critic.chat([dict(role="system", content=CRITIC_SYSTEM),
                                  dict(role="user", content=json.dumps(critic_input, default=str)[:12000])])
        self.add_usage(reply["usage"])
        reply_text = reply["content"].strip()
        try:                                   # the reply should be one JSON object: take it from the first { to the last }
            return json.loads(reply_text[reply_text.index("{"):reply_text.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return salvage_review(reply_text)

    def add_usage(self, usage):
        """Add one model call's tokens and cost to the run's total."""
        for key in self.usage:
            self.usage[key] += usage.get(key, 0) or 0


def salvage_review(reply_text):
    """A critic reply cut off mid-JSON (it hit its token limit) still shows its decision: keep it and
    the objections it finished. Only a reply with no visible decision counts as accept. (Until
    2026-11-22 every unparseable reply counted as accept; in the test run that let 10 intended
    rejections through.)"""
    decision = re.search(r'"decision"\s*:\s*"(accept|reject)"', reply_text)
    objections_part = (reply_text.split('"objections"', 1)[1].split('"suggested_check"', 1)[0]
                       if '"objections"' in reply_text else "")
    objections = []
    for raw in re.findall(r'"((?:[^"\\]|\\.)*)"', objections_part):          # complete strings only
        try:
            objections.append(json.loads(f'"{raw}"'))
        except json.JSONDecodeError:
            pass
    return dict(decision=decision[1] if decision else "accept", objections=[o for o in objections if len(o) > 15],
                parse_error=reply_text[:200], salvaged=bool(decision))


# ------------------------------------------------------------------ the loop
def run(workspace, question, llm, config, critic=None, log=None, on_event=None):
    """Answer one question about one well. Returns the trace (a dict).

    critic    the model that reviews answers (None = no critic)
    log       optional open file: the trace is appended to it as one JSON line
    on_event  optional callback on_event(call, context), called after every tool call (the demo app
              uses it to draw the timeline while the agent works)
    """
    started = time.time()
    context = Context(config, question, critic)
    tool_schemas = tools.schemas(config.tools)
    messages = [dict(role="system", content=config.system),
                dict(role="user", content=task_prompt(workspace.well, question))]
    times_called = {}             # (tool name, arguments) -> how often the model has made exactly that call
    turns_without_tools = 0       # turns where the model wrote text instead of calling a tool
    stop_reason = "max_steps"

    for step in range(config.max_steps):
        # Force submit_answer when the money or the steps run out, or when the model has stopped calling tools.
        must_answer_now = (context.usage["cost_usd"] > config.max_cost_usd or step >= config.max_steps - 2
                           or turns_without_tools >= 2)
        if must_answer_now:
            messages.append(dict(role="user", content="Budget reached. Call submit_answer now with what you have "
                                 "(abstain if the evidence is insufficient)."))
        forced_tool = {"type": "function", "function": {"name": "submit_answer"}} if must_answer_now else None

        # SENSE + DECIDE: one model call. The reply holds text, tool calls, or both.
        reply = llm.chat(messages, tools=tool_schemas, tool_choice=forced_tool)
        context.add_usage(reply["usage"])

        if not reply["tool_calls"]:
            # Text only: remind the model to use tools; give up after four such turns.
            messages.append(dict(role="assistant", content=reply["content"] or ""))
            turns_without_tools += 1
            if turns_without_tools > 3:
                stop_reason = "no_tool_calls"
                break
            if turns_without_tools < 2:
                messages.append(dict(role="user", content="Continue with tool calls; finish with submit_answer."))
            continue

        # Keep the model's tool calls in the chat history (OpenAI function-calling format).
        messages.append(dict(role="assistant", content=reply["content"] or None, tool_calls=[
            dict(id=tc["id"], type="function", function=dict(name=tc["name"], arguments=json.dumps(tc["arguments"])))
            for tc in reply["tool_calls"]]))

        # ACT: run each tool call, screen its result and hand it back to the model.
        answered = False
        for tool_call in reply["tool_calls"]:
            name, arguments = tool_call["name"], tool_call["arguments"]
            call_id = f"c{len(context.calls) + 1}"
            signature = (name, json.dumps(arguments, sort_keys=True))
            times_called[signature] = times_called.get(signature, 0) + 1
            if name not in config.tools:
                result = {"error": f"tool {name} is not available in this configuration"}
                result_text = json.dumps(result)
            elif "_unparseable" in arguments:              # llm.py marks arguments whose JSON was cut off
                result = {"error": "your arguments were not valid JSON (cut off?). Send the call again with complete JSON."}
                result_text = json.dumps(result)
            elif times_called[signature] > config.max_repeats and name != "submit_answer":     # loop detection
                result = {"error": "identical call repeated; use the earlier result or try a different check"}
                result_text = json.dumps(result)
            else:
                # Validated and run by the tool registry. For submit_answer this is where the gates run.
                result, result_text = tools.call(workspace, name, arguments, context)
            guard_hits = []
            if config.guard:                               # instruction-like document text is marked as data
                result_text, guard_hits = annotate(result_text)
            context.calls.append(dict(id=call_id, name=name, args=arguments, text=result_text, guard_hits=guard_hits,
                                      step=step, verdict=result.get("verdict") if isinstance(result, dict) else None))
            context.call_ids.add(call_id)
            if on_event:
                on_event(context.calls[-1], context)
            # REFLECT: next turn the model reads the result, tagged with the id it must cite.
            messages.append(dict(role="tool", tool_call_id=tool_call["id"], content=f"[{call_id}] {result_text}"))
            if name == "submit_answer" and isinstance(result, dict) and result.get("accepted"):
                answered = True
        if answered:
            stop_reason = "answered"
            break

    if context.ledger.answer is None:
        # No answer passed the gates within budget: refuse rather than release an unverified answer.
        context.ledger.answer = dict(verdict="abstain", confidence=0.0, evidence=[], fallback=True,
                                     explanation=f"No answer passed the checks within the budget (stop: {stop_reason}).")
    trace = dict(config=config.name, model=getattr(llm, "model", "?"), well=workspace.well, question=question,
                 answer=context.ledger.answer, stop=stop_reason, steps=step + 1, n_calls=len(context.calls),
                 calls=[dict(c) for c in context.calls], ledger=context.ledger.table(),
                 rejections=context.rejections, skeptic_reviews=context.skeptic_reviews, usage=context.usage,
                 guard_hits=[h for c in context.calls for h in c["guard_hits"]], seconds=round(time.time() - started, 1))
    if log:
        log.write(json.dumps(trace, default=str) + "\n")
        log.flush()
    return trace
