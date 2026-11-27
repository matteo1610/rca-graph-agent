# rca-graph-agent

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

Run unit and dataset-backed tests with:

```sh
PYTHONPATH=src ./.venv/bin/python -m unittest discover -s tests -v
```

The three-case integration test is skipped if the RE3-OB sample data is absent.