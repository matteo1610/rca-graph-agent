# rca-graph-agent

An NLP-driven root-cause analysis prototype for microservice incidents. It
combines deterministic analysis of logs, traces, and metrics with a LangGraph
agent that plans an investigation, gathers telemetry evidence, proposes a
ranked diagnosis, and checks its citations before accepting the result.

The project uses the [RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval)
RE3-OB dataset. The current evaluation compares three variants over the same
30 cases; results and limitations are summarized below.

## Architecture

```mermaid
flowchart TD
    S([Start]) --> R{Valid case?}
    R -- no --> E([End])
    R -- yes --> P[Planner]
    P --> A[Agent]
    A -- tool call --> T[Telemetry tools]
    T --> A
    A -- diagnosis --> J[Grounding judge]
    J -- grounded or retry limit --> E
    J -- ungrounded and retries remain --> P
```

The telemetry tools produce compact, structured findings rather than sending
raw datasets to the model. The graph persists execution state with SQLite
checkpoints. See [the report outline](docs/report/report-rca-graph-agent.pdf)
for the planned academic write-up.

## Python environment

This project uses Python 3.11 and [uv](https://docs.astral.sh/uv/). Install the
locked dependencies with:

```sh
uv sync
```

Run Python commands inside the project environment with `uv run`, for example:

```sh
uv run python --version
```

The dependencies include LangGraph, the data-science stack, and LangChain
integrations for Google Gemini and Groq.

## Dataset

Download the 30-case RE3-OB subset from the
[RCAEval Hugging Face dataset](https://huggingface.co/datasets/phamquiluan/RCAEval):

```sh
uv run python scripts/download_rcaeval.py
```

This fetches only `re3ob_*` cases, plus the case index and dataset card, into
`data/raw/rcaeval/`. Raw data is excluded from Git. The index contains ground-truth
labels; use it for evaluation, not as model input.

Inspect one downloaded case and its ground-truth labels with:

```sh
uv run python scripts/inspect_rcaeval_case.py --case re3ob_adservice_f3_1
```

The script reads the compact `.parquet` telemetry files (and also accepts original
`.json`/`.csv` telemetry files when present), `inject_time.txt`, and labels from
`cases.parquet`.

### Trace-flow analysis

`src/tools/trace_flow.py` provides `analyze_trace_flow(traces, inject_time, delta_seconds)`.
The window is inclusive and uses RCAEval's `startTimeMillis` (epoch milliseconds)
with `inject_time` and `delta_seconds` in seconds. Status code `0` is successful,
non-zero codes are errors, and null codes are excluded from error-rate denominators.
P95 durations remain in the trace data's native units. Failed client spans use
their `hipstershop.*Service/Operation` name to identify the destination service
when no server span is present in the trace.

### Metric-shift analysis

`src/tools/metric_shift.py` provides
`compute_metric_shifts(metrics, inject_time, w_pre_seconds, w_post_seconds)`.
It analyzes columns ending in `_cpu`, `_mem`, `_socket`, `_latency-50`, or
`_latency-90`; the baseline is `[inject_time - w_pre_seconds, inject_time)` and
the fault window is `[inject_time, inject_time + w_post_seconds]`. The signed
robust z-score compares the fault-window median to the baseline median using
`1.4826 × MAD`. If baseline MAD is zero, the z-score is undefined (`None`), but
sample counts and median delta are still returned.

### Prompt-ready summaries

`src/tools/prompt_summaries.py` provides compact JSON serializers for log, trace,
and metric results. They include up to three top findings by default, truncate
long text, and omit raw spans and metric rows. The three-case integration test
checks that the combined summaries for each case stay under 2 KiB UTF-8. This
is a size bound, not a model-specific token count; the project has not selected
an LLM tokenizer yet.

### LangGraph execution and checkpoints

`src/graph.py` provides
`build_graph(model, available_tools, checkpointer, max_retries=2, use_judge=True)`.
The same configured tool list is bound to the agent and registered with `ToolNode`.
The graph ends after a grounded verdict, retries an ungrounded verdict only while
`loop_count < max_retries`, and caps the state-provided retry limit at the graph's
configured maximum. `loop_count` counts re-planning attempts; the initial plan does
not consume a retry. Set `use_judge=False` for the agent ablation; it retains
planning and telemetry-tool calls but routes completed diagnoses directly to `END`.

The graph requires a caller-managed `SqliteSaver` context and a stable, unique
`thread_id` for checkpoint lookup:

Run from the repository root with `PYTHONPATH=src`, after configuring `model`,
`case_id`, `inject_time`, and the LangChain-compatible `telemetry_tools` list:

```python
from pathlib import Path

from graph import build_graph
from langgraph.checkpoint.sqlite import SqliteSaver

Path("data/checkpoints").mkdir(parents=True, exist_ok=True)
config = {"configurable": {"thread_id": case_id}}
with SqliteSaver.from_conn_string("data/checkpoints/rca.sqlite") as saver:
    app = build_graph(model, telemetry_tools, checkpointer=saver, max_retries=2)
    result = app.invoke(
        {"case_id": case_id, "inject_time": inject_time, "max_retries": 2},
        config=config,
    )
    saved_state = app.get_state(config)
```

Diagnosis and judge models are validated with Pydantic, then kept as JSON-native
dictionaries in graph state so SQLite checkpoint serialization remains portable.
`telemetry_tools` must be LangChain-compatible tools; adapting the existing
DataFrame-based analysis functions to case-facing tools is separate from graph
assembly.

### Evaluation metrics

`eval/metrics.py` loads labels from the `cases` index (default dataset `RE3-OB`)
and computes per-case and aggregate metrics. `AC@1` and `AC@3` are binary hits
for the root-cause service in the first one or three unique ranked predictions.
`Avg@5` is the mean of binary hit@k scores for k=1..5; a case with no predictions
scores zero. Accuracy and grounding rates are fractions from 0 to 1.

Evidence citations use paths to structured findings, such as
`log_nlp.templates[0]`, `trace_flow.failed_edges[0]`, and `metric_shift.top[0]`.
Grounding verifies the cited finding exists and has the fields expected for that
tool output; it does not claim semantic entailment. Aggregate grounding is
citation-weighted. Latency and tool calls are averaged per case. Token totals are
`None` unless every evaluated case has a recorded count; coverage counts are
included so missing usage metadata is explicit.

Example:

```python
import pandas as pd

from eval.metrics import (
    aggregate_case_metrics,
    evaluate_case,
    load_rcaeval_ground_truth,
)

labels = load_rcaeval_ground_truth(
    pd.read_parquet("data/raw/rcaeval/cases.parquet"),
    case_ids=["re3ob_adservice_f3_1"],
)
case_metrics = evaluate_case(
    "re3ob_adservice_f3_1",
    labels["re3ob_adservice_f3_1"],
    diagnosis.top_k_services,
    evidence_citations=diagnosis.evidence_citations,
    tool_outputs=tool_outputs_by_name,
    latency_seconds=elapsed_seconds,
    tool_calls=tool_call_count,
    input_tokens=input_token_count,
    output_tokens=output_token_count,
)
summary = aggregate_case_metrics([case_metrics])
```

### Matched baseline and ablation benchmark

`eval/baselines.py` adapts each case's Parquet logs, metrics, and traces to the
existing analyzers and exposes compact LangChain telemetry tools. It also builds
the zero-shot input from nearby raw rows, truncating individual fields and
enforcing a total character limit.

`eval/run_benchmark.py` runs the following variants on the same case IDs:

1. `zero_shot`: one structured model call with a bounded raw telemetry excerpt,
   without the graph or telemetry tools.
2. `agent_no_judge`: planner, telemetry tools, and diagnosis agent, with the
   judge/re-planning node disabled.
3. `full_system`: the complete planner, tools, agent, judge, and bounded retries.

By default the harness selects every case in the requested dataset (default
`RE3-OB`). Pass `--cases` to choose an explicit split. The model is injected
through a zero-argument factory so the harness stays provider-agnostic. The
included `eval.gemini_model:create_chat_model` factory selects Gemini 3.8 Flash;
`eval.gemini_model:create_flash_lite_model` selects Gemini 3.5 Flash-Lite. Both
pace calls at 10 requests per minute to stay below the tested free-tier limit.
Set `GOOGLE_API_KEY` in the environment, or use a local root `.env` file with
`uv run --env-file .env`. Example:

```sh
PYTHONPATH=src:. uv run --env-file .env python -m eval.run_benchmark \
  --model-factory eval.gemini_model:create_chat_model \
  --model-label gemini-3.8-flash \
  --dataset RE3-OB \
  --output data/benchmark-results/re3-ob.json
```

For the Flash-Lite alternative, use
`--model-factory eval.gemini_model:create_flash_lite_model` and set the matching
`--model-label`. Other LangChain providers can be supplied with their own
zero-argument factory. The report is atomically updated after each completed
variant/case. If a run is interrupted, rerun the same command with `--resume`;
the runner checks that the dataset, model label, case split, and variants match.

The JSON report contains each diagnosis, ground-truth label, per-case metrics,
and per-variant aggregates. Token totals are collected only when the model
provider reports them through LangChain callbacks; missing counts remain
explicitly unavailable. A live run completed on all 30 RE3-OB cases with
`gemini-3.5-flash-lite`, producing 90 variant/case results. The [full benchmark
report](data/benchmark-results/re3-ob-gemini-3.5-flash-lite-full.json) and
[three-case smoke report](data/benchmark-results/gemini-3.5-flash-lite-smoke.json)
are committed with the repository.

| Variant | AC@1 | AC@3 | Avg@5 | Evidence grounding | Mean latency | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| `zero_shot` | 0.633 | 0.633 | 0.633 | 0/53 (0%) | 6.21 s | 0.00 |
| `agent_no_judge` | 0.967 | 1.000 | 0.993 | 86/88 (97.7%) | 18.87 s | 3.00 |
| `full_system` | 1.000 | 1.000 | 1.000 | 87/87 (100%) | 30.37 s | 3.33 |

Provider-reported input/output token totals were 109,085/3,029 for zero-shot,
43,865/7,128 for agent without judge, and 98,579/9,449 for the full system.
These are results from one run on this 30-case split, not a repeated or
statistically controlled comparison. Grounding is a structural check that
citations resolve against available tool output; it does not prove semantic
entailment. The zero-shot variant has no tool output against which citations can
be verified, so its 0% rate should not be interpreted as a semantic assessment.

#### Error analysis

Manual review of the 12 top-1 misses (11 zero-shot, one no-judge) found three
patterns:

- **Caller/hub mistaken for origin (10 zero-shot cases):** `frontend` was ranked
  first in four `adservice` and six `emailservice` cases, although the failing
  trace edges targeted the labeled service (`frontend -> adservice` or
  `checkoutservice -> emailservice`).
- **Raw metric signal without baseline context (one zero-shot case):** for
  `re3ob_emailservice_f3_1`, the model chose `currencyservice` based on a raw CPU
  value; the analyzed failing edge instead pointed from `checkoutservice` to
  `emailservice`.
- **Caller ranked above failing child (one no-judge case):** the same
  `emailservice` case had the correct `checkoutservice -> emailservice` chain
  but ranked the caller first. The full-system variant ranked `emailservice`
  first.

No noisy-template over-merging or judge false-positive rejection appeared in
these reviewed failures; the full-system variant had no top-1 misses in this
run. These observations are descriptive, based on one run with repeated fault
families, and do not establish generalization.

Run the deterministic three-case graph trace with:

```sh
PYTHONPATH=src ./.venv/bin/python -m unittest discover -s tests -p 'test_graph_cases_integration.py' -v
```

This harness uses real RE3-OB telemetry with controlled model/judge doubles. It
checks unsupported-service rejection, judge feedback reaching the next plan, and
the graph's streamed node sequence; it does not measure live LLM judge quality.

## Limitations

- The full comparison is a single run on one 30-case RE3-OB split and one model;
  it is exploratory, not a statistically controlled result or evidence of
  generalization.
- Citation grounding checks whether a citation path resolves to a structured
  tool finding. It does not establish that the finding semantically entails the
  diagnosis.
- The zero-shot baseline has no tool output to check citations against, so its
  0% structural grounding rate is not comparable to the agent variants.
- Log role extraction and trace destination inference are heuristic. The
  analysis tools rank evidence; they do not prove causality.

Run unit and dataset-backed tests with:

```sh
PYTHONPATH=src:. ./.venv/bin/python -m unittest discover -s tests -v
```

The three-case integration test is skipped if the RE3-OB sample data is absent.