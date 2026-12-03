# Demo guide

How to show Skeptic in about five minutes, what each part of the page means, and where it lives in the code.
The safe path replays saved runs, so it needs no API key and no network.

## Start the app

```bash
cd ~/Desktop/CSC_Project/skeptic
.venv/bin/streamlit run app.py          # opens http://localhost:8501
```

Before the meeting, open it once and check that the Replay mode shows the demo runs. Keep a terminal ready for
`.venv/bin/python -m pytest -q` (62 tests, about 15 s, no key needed).

## The project in one minute

Drilling records disagree with each other. Daily reports are typed by hand; rig sensors freeze, drift or run on
the wrong clock. Ask a chatbot about a well and you get a fluent, confident answer even when the records cannot
support one.

Skeptic is an agent that investigates instead of answering from memory. It has 25 tools: read the records,
check data quality, and run engineering models (torque and drag, friction, a hook-load physics check). Before
any answer is released it must pass gates:

1. every cited piece of evidence is a real tool call from this run;
2. every number in the answer appears in a tool result (no invented numbers);
3. at least two rival explanations were written down and tested;
4. a friction factor is reported only if the data actually determine it;
5. a second model call (the critic) tries to refute the answer;
6. text inside documents that tries to instruct the AI is marked as data, never obeyed.

If nothing survives the gates, it abstains and says what measurement would settle the question.

I tested it on a benchmark I built by planting known faults in the public Utah FORGE well data: 63 held-out
tasks, frozen before testing, 3 runs each. Skeptic matched a standard ReAct agent on accuracy (0.757 vs 0.778,
p = 0.70) but cut confidently wrong answers from 12.7% to 6.9% (p = 0.017). The contribution is trust, not
accuracy: when Skeptic says it is sure, it is right more often (90% vs 83% at confidence 0.7 or higher).

## The demo, step by step

Sidebar: Well = FORGE, Agent = Skeptic: full system, Mode = **Replay a saved run**.

### 1. A real answer, and the gates at work (about 2 min)

Run = `results/demo`, Trace = `skeptic · demo-friction-deep-trips-13-20-dec · demo`.

- **Answer card:** ANSWER, friction factor 0.35, confidence 70%, 11 tool calls, about 1 cent.
- **How it got there** (left), read top to bottom:
  - `c1` *Can friction be determined?* → **identifiable**. It checks this before fitting anything.
  - `c2` *Friction trip by trip*: six trips. The five deep pull-out trips agree (0.32 to 0.38); one trip in
    the other direction gave 0.46.
  - `c3` *Hook-load physics check* → **consistent with friction**: no reading falls outside what friction can explain.
  - `c4` *Calculate*: the mean of the five pull-out trips, 0.345. Numbers it derives also come from a tool.
  - `c5` *Submit an answer* → **sent back by the gates**.
  - `c6` to `c9`: it writes two rival hypotheses and tests them.
  - `c10` sent back again; `c11` accepted.
- **Gates that sent an answer back** (right): attempt 1 contained the number 52, which no tool produced, and had
  no rival hypotheses. Attempt 2 contained 95, also from no tool. *The model really did invent numbers, and the
  verifier caught them both times.*
- **Hypotheses:** H1 "friction is about 0.35" supported; H2 "the hook-load readings are wrong" refuted.
- **Inspect a step:** pick `c1` to show the raw tool output behind a step.

### 2. "I don't know," and why (about 1 min)

Same run file, Trace = `skeptic · demo-logging-trips-26-29-dec · demo`.

- **ABSTAIN.** The friction check says **not identifiable**. The trips disagree (−0.32 to 0.125), and two values
  are physically impossible (negative friction).
- The physics check finds readings that **no friction factor explains** (trip 133 pick-ups below the zero-friction
  load). That points to a record or sensor problem, not friction.
- A plain chatbot would have averaged these numbers and reported a friction factor. Skeptic refuses and says why.

### 3. Side by side with the baseline (about 1.5 min)

Run = `results/test_set/llm`. Click the Trace box and type `unit-control-1` to filter.

- `react · test-unit-control-1 · seed 2 · wrong`: the question asks for the pick-up weight **in klb**. ReAct makes
  one lookup and answers **380000 lb** with 90% confidence.
- `skeptic · test-unit-control-1 · seed 2 · correct`: **380 klb**. It makes 18 calls and checks the report value
  against the rig's own hook-load record, which ran about 205 to 219 klb that day. It answers what the report says
  and flags that 380 is probably a carried-forward entry. The gates send it back once (two numbers no tool
  produced, no rival hypotheses), it puts two hypotheses on the ledger, and the critic accepts with objections.
- Close with the headline numbers from the "project in one minute" section above.

### 4. Optional: a live run (costs about $0.01 to $0.03, needs internet)

Mode = **Ask a question**, then click **Friction · deep trips** and **Investigate**. The timeline fills in while
the agent works. A live run can differ from the saved one (the model is not deterministic), which is why the
benchmark uses three seeds. If the network fails, go back to Replay.

The sidebar's **Sabotage the data** plants a fault in a copy of the well before the run, for example
*shift rig clock +90 min* together with the **Clock vs report** example.

## What each part of the page is

| On the page | What it shows | Code |
|---|---|---|
| Answer card | Verdict, value, confidence, cost, explanation | `skeptic/ui.py` `answer_card` |
| How it got there | One row per tool call: id, tool group, result, arguments | `ui.timeline`, `ui.timeline_row` |
| Tool group tags | EVIDENCE (read records), CHECK (data quality), PHYSICS (models), LEDGER (hypotheses) | `harness.py` tool lists |
| Gates that sent an answer back | Each rejected attempt and its reasons | `harness.py` `Context.check_answer` |
| Skeptic critic | ACCEPT or REJECT, objections, suggested check | `harness.py` `Context.review` |
| Hypotheses | The ledger: statement, test, status, evidence ids | `skeptic/agent/ledger.py` |
| Live timeline | Redrawn after every tool call during a live run | `harness.run(on_event=...)` in `app.py` |

## Questions likely during the demo

- **Is the critic a different model?** Same model (Claude Haiku 5.5) with a different prompt. It sees only the
  question, the answer, the ledger and the cited tool results, not the conversation that produced them.
- **Why was a correct answer sent back?** The gates check how an answer is supported, not whether it is right:
  an invented number is rejected even when the conclusion is correct.
- **Why does the critic accept while listing objections?** Objections are concerns; a rejection means one of them
  would change the conclusion.
- **Does the app show LSU data?** No. The LSU well appears only on this machine, and the demo uses public FORGE data.
- **Where is the loop?** `skeptic/agent/harness.py`, function `run`; see `CODE_TOUR.md`.
