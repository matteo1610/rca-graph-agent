# RCA Graph Agent

An NLP-driven root-cause analysis prototype for microservice incidents. It
combines log, trace, and metric analysis with a LangGraph agent that investigates
telemetry and returns a ranked diagnosis with evidence.

See the [project report](docs/report/report-rca-graph-agent.pdf) for methodology,
design details, experiments, results, and limitations.

![RCA Graph Agent architecture](docs/diagrams/rca-graph-agent-architecture-dark.png)

## Project structure

```text
.
├── data/                                        # Local datasets, checkpoints, and benchmark outputs
├── docs/                                        # Architecture diagrams and project report
├── eval/                                        # Benchmark runner, baselines, and metrics
├── scripts/                                     # Dataset download and inspection utilities
├── src/
│   ├── graph.py
│   ├── state.py
│   ├── nodes/                                   # LangGraph nodes
│   └── tools/                                   # Log, trace, and metric analysis
├── tests/                                       # Unit and integration tests
├── LICENSE
├── pyproject.toml
└── uv.lock
```

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python scripts/download_rcaeval.py
```

The download script fetches the 30-case RE3-OB subset into `data/raw/rcaeval/`.
Local data, checkpoints, and benchmark outputs are excluded from Git.

## Run the benchmark

Set `GOOGLE_API_KEY` in your environment, then run. If using a root `.env` file,
add `--env-file .env` after `uv run`.

```sh
PYTHONPATH=src:. uv run python -m eval.run_benchmark \
  --model-factory eval.gemini_model:create_flash_lite_model \
  --model-label gemini-3.5-flash-lite \
  --dataset RE3-OB \
  --output data/benchmark-results/re3-ob.json
```

Use `--cases` to select cases or `--resume` to continue a matching interrupted
run. The benchmark compares zero-shot, agent-without-judge, and full-system
variants.

## Tests

```sh
PYTHONPATH=src:. uv run python -m unittest discover -s tests -v
```

Dataset-backed tests use the downloaded RE3-OB data; the integration test is
skipped when the sample data is unavailable.

## Results snapshot

Accuracy on one 30-case RE3-OB benchmark run:

| Variant | AC@1 | AC@3 |
|---|---:|---:|
| Zero-shot | 63.3% | 63.3% |
| Agent without judge | 96.7% | 100% |
| Full system | 100% | 100% |

AC@k measures whether the root-cause service appears in the top k predictions.
These exploratory results are from a single run and do not establish
generalization; see the [report](docs/report/report-rca-graph-agent.pdf) for
methodology and limitations.

## License

This project is licensed under the [MIT License](LICENSE).
