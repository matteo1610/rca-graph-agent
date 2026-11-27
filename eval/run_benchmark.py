"""Run matched RCAEval cases across zero-shot, no-judge, and full-agent variants."""

from __future__ import annotations

import argparse
import importlib
import json
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.outputs import LLMResult
from langgraph.checkpoint.sqlite import SqliteSaver

from eval.baselines import CaseTelemetry, run_zero_shot_baseline
from eval.metrics import (
    CaseMetrics,
    EvaluationSummary,
    aggregate_case_metrics,
    evaluate_case,
    load_rcaeval_ground_truth,
)
from graph import build_graph
from state import DiagnosisOutput


VARIANTS = ("zero_shot", "agent_no_judge", "full_system")
_INPUT_USAGE_KEYS = ("input_tokens", "prompt_tokens")
_OUTPUT_USAGE_KEYS = ("output_tokens", "completion_tokens")


def _read_usage_count(mapping: object, keys: tuple[str, ...]) -> int | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, Integral) and not isinstance(value, bool) and value >= 0:
            return int(value)
    return None


def _extract_usage_counts(result: LLMResult) -> tuple[int | None, int | None]:
    input_count = None
    output_count = None
    for generations in result.generations:
        for generation in generations:
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None)
            if input_count is None:
                input_count = _read_usage_count(usage, _INPUT_USAGE_KEYS)
            if output_count is None:
                output_count = _read_usage_count(usage, _OUTPUT_USAGE_KEYS)
            if input_count is not None and output_count is not None:
                return input_count, output_count

    output = result.llm_output
    if isinstance(output, Mapping):
        for key in ("token_usage", "usage", "usage_metadata"):
            usage = output.get(key)
            if input_count is None:
                input_count = _read_usage_count(usage, _INPUT_USAGE_KEYS)
            if output_count is None:
                output_count = _read_usage_count(usage, _OUTPUT_USAGE_KEYS)
            if input_count is not None and output_count is not None:
                break
    return input_count, output_count


class TokenUsageCollector(BaseCallbackHandler):
    """Collect provider-reported token counts without assuming a provider schema."""

    def __init__(self) -> None:
        self._input_counts: list[int | None] = []
        self._output_counts: list[int | None] = []

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        input_count, output_count = _extract_usage_counts(response)
        self._input_counts.append(input_count)
        self._output_counts.append(output_count)

    @staticmethod
    def _complete_total(counts: list[int | None]) -> int | None:
        if not counts or any(count is None for count in counts):
            return None
        return sum(count for count in counts if count is not None)

    def totals(self) -> tuple[int | None, int | None]:
        return (
            self._complete_total(self._input_counts),
            self._complete_total(self._output_counts),
        )


@dataclass(frozen=True, slots=True)
class CaseRun:
    variant: str
    case_id: str
    ground_truth_service: str
    diagnosis: dict[str, object]
    metrics: CaseMetrics


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    run_id: str
    dataset: str
    model_label: str
    case_ids: list[str]
    variants: tuple[str, ...]
    results: list[CaseRun]
    summaries: dict[str, EvaluationSummary]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _tool_outputs_and_count(
    result: dict[str, Any],
) -> tuple[dict[str, object], int]:
    outputs: dict[str, object] = {}
    tool_calls = 0
    for message in result.get("messages", []):
        if isinstance(message, ToolMessage):
            tool_calls += 1
            if message.name:
                outputs[message.name] = message.content
    return outputs, tool_calls


def _evaluate_run(
    *,
    variant: str,
    case_id: str,
    ground_truth: str,
    diagnosis: DiagnosisOutput,
    tool_outputs: dict[str, object],
    tool_calls: int,
    elapsed: float,
    token_usage: TokenUsageCollector,
) -> CaseRun:
    input_tokens, output_tokens = token_usage.totals()
    metrics = evaluate_case(
        case_id,
        ground_truth,
        diagnosis.top_k_services,
        evidence_citations=diagnosis.evidence_citations,
        tool_outputs=tool_outputs,
        latency_seconds=elapsed,
        tool_calls=tool_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    return CaseRun(
        variant=variant,
        case_id=case_id,
        ground_truth_service=ground_truth,
        diagnosis=diagnosis.model_dump(mode="json"),
        metrics=metrics,
    )


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _case_run_from_dict(value: object) -> CaseRun:
    if not isinstance(value, dict):
        raise ValueError("saved benchmark results must be JSON objects")
    try:
        metrics = CaseMetrics(**value["metrics"])
        run = CaseRun(
            variant=value["variant"],
            case_id=value["case_id"],
            ground_truth_service=value["ground_truth_service"],
            diagnosis=value["diagnosis"],
            metrics=metrics,
        )
    except (KeyError, TypeError) as error:
        raise ValueError("saved benchmark result has an invalid shape") from error
    if run.variant not in VARIANTS:
        raise ValueError(f"saved benchmark has an unknown variant: {run.variant!r}")
    if run.metrics.case_id != run.case_id:
        raise ValueError("saved benchmark case ID does not match its metrics")
    return run


def run_benchmark(
    model: BaseChatModel,
    *,
    data_dir: str | Path = "data/raw/rcaeval",
    cases_index_path: str | Path = "data/raw/rcaeval/cases.parquet",
    dataset: str = "RE3-OB",
    case_ids: Sequence[str] | None = None,
    checkpoint_path: str | Path = "data/checkpoints/benchmark.sqlite",
    progress_path: str | Path | None = None,
    resume: bool = False,
    model_label: str = "unspecified",
    max_retries: int = 2,
    raw_prompt_max_chars: int = 12_000,
) -> BenchmarkReport:
    """Evaluate every variant on the same selected ground-truth case IDs."""
    if not isinstance(model, BaseChatModel):
        raise TypeError("model must be a LangChain BaseChatModel")
    if not isinstance(model_label, str) or not model_label.strip():
        raise ValueError("model_label must be a non-empty string")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    if not isinstance(max_retries, Integral) or isinstance(max_retries, bool):
        raise TypeError("max_retries must be an integer")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    if (
        not isinstance(raw_prompt_max_chars, Integral)
        or isinstance(raw_prompt_max_chars, bool)
    ):
        raise TypeError("raw_prompt_max_chars must be an integer")
    if raw_prompt_max_chars < 1:
        raise ValueError("raw_prompt_max_chars must be positive")
    max_retries = int(max_retries)
    raw_prompt_max_chars = int(raw_prompt_max_chars)

    index = pd.read_parquet(cases_index_path)
    labels = load_rcaeval_ground_truth(
        index,
        dataset=dataset,
        case_ids=case_ids,
    )
    selected_case_ids = (
        list(case_ids) if case_ids is not None else sorted(labels)
    )
    run_id = uuid.uuid4().hex
    checkpoint_file = Path(checkpoint_path)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    progress_file = Path(progress_path) if progress_path is not None else None
    case_runs: list[CaseRun] = []
    if resume:
        if progress_file is None:
            raise ValueError("resume requires progress_path")
        if not progress_file.is_file():
            raise FileNotFoundError(f"benchmark progress file not found: {progress_file}")
        saved = json.loads(progress_file.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("status") != "in_progress":
            raise ValueError("only an in-progress benchmark can be resumed")
        expected = {
            "dataset": dataset,
            "model_label": model_label.strip(),
            "case_ids": selected_case_ids,
            "variants": list(VARIANTS),
        }
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "saved benchmark dataset, model label, split, or variants do not match"
            )
        saved_run_id = saved.get("run_id")
        saved_results = saved.get("completed_results")
        if not isinstance(saved_run_id, str) or not saved_run_id:
            raise ValueError("saved benchmark is missing its run ID")
        if not isinstance(saved_results, list):
            raise ValueError("saved benchmark is missing completed results")
        run_id = saved_run_id
        case_runs = [_case_run_from_dict(result) for result in saved_results]
        completed_pairs = [(run.variant, run.case_id) for run in case_runs]
        if len(set(completed_pairs)) != len(completed_pairs):
            raise ValueError("saved benchmark contains duplicate variant/case results")
        allowed_pairs = {
            (variant, case_id)
            for case_id in selected_case_ids
            for variant in VARIANTS
        }
        if not set(completed_pairs).issubset(allowed_pairs):
            raise ValueError("saved benchmark contains results outside the selected split")
    execution_id = uuid.uuid4().hex

    def persist_progress(status: str) -> None:
        if progress_file is None:
            return
        payload: dict[str, object] = {
            "status": status,
            "run_id": run_id,
            "dataset": dataset,
            "model_label": model_label.strip(),
            "case_ids": selected_case_ids,
            "variants": list(VARIANTS),
        }
        if status == "completed":
            payload.update(report.to_dict())
        else:
            payload["completed_results"] = [
                asdict(case_run) for case_run in case_runs
            ]
        _write_json_atomic(progress_file, payload)

    persist_progress("in_progress")
    completed_pairs = {(run.variant, run.case_id) for run in case_runs}
    with SqliteSaver.from_conn_string(str(checkpoint_file)) as checkpointer:
        for case_id in selected_case_ids:
            telemetry = CaseTelemetry.load(data_dir, case_id)
            for variant in VARIANTS:
                if (variant, case_id) in completed_pairs:
                    continue
                token_usage = TokenUsageCollector()
                callbacks = [token_usage]

                if variant == "zero_shot":
                    start = time.perf_counter()
                    diagnosis = run_zero_shot_baseline(
                        model,
                        telemetry,
                        max_chars=raw_prompt_max_chars,
                        callbacks=callbacks,
                    )
                    elapsed = time.perf_counter() - start
                    tool_outputs: dict[str, object] = {}
                    tool_calls = 0
                else:
                    app = build_graph(
                        model,
                        telemetry.build_tools(),
                        checkpointer=checkpointer,
                        max_retries=max_retries,
                        use_judge=(variant == "full_system"),
                    )
                    config = {
                        "configurable": {
                            "thread_id": f"{execution_id}:{variant}:{case_id}"
                        },
                        "callbacks": callbacks,
                    }
                    start = time.perf_counter()
                    state = app.invoke(
                        {
                            "case_id": case_id,
                            "inject_time": telemetry.inject_time,
                            "max_retries": max_retries,
                        },
                        config=config,
                    )
                    elapsed = time.perf_counter() - start
                    diagnosis = DiagnosisOutput.model_validate(
                        state["draft_diagnosis"]
                    )
                    tool_outputs, tool_calls = _tool_outputs_and_count(state)

                case_run = _evaluate_run(
                    variant=variant,
                    case_id=case_id,
                    ground_truth=labels[case_id],
                    diagnosis=diagnosis,
                    tool_outputs=tool_outputs,
                    tool_calls=tool_calls,
                    elapsed=elapsed,
                    token_usage=token_usage,
                )
                case_runs.append(case_run)
                completed_pairs.add((variant, case_id))
                persist_progress("in_progress")

    case_order = {case_id: index for index, case_id in enumerate(selected_case_ids)}
    variant_order = {variant: index for index, variant in enumerate(VARIANTS)}
    case_runs.sort(
        key=lambda run: (case_order[run.case_id], variant_order[run.variant])
    )
    summaries = {
        variant: aggregate_case_metrics(
            [run.metrics for run in case_runs if run.variant == variant]
        )
        for variant in VARIANTS
    }
    report = BenchmarkReport(
        run_id=run_id,
        dataset=dataset,
        model_label=model_label.strip(),
        case_ids=selected_case_ids,
        variants=VARIANTS,
        results=case_runs,
        summaries=summaries,
    )
    persist_progress("completed")
    return report


def _load_model_factory(specification: str) -> BaseChatModel:
    module_name, separator, attribute_name = specification.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError("model factory must use the form 'package.module:factory'")
    factory = getattr(importlib.import_module(module_name), attribute_name)
    model = factory()
    if not isinstance(model, BaseChatModel):
        raise TypeError("model factory must return a LangChain BaseChatModel")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-factory",
        required=True,
        help="Zero-argument import path, e.g. my_project.models:create_chat_model",
    )
    parser.add_argument("--model-label", default="unspecified")
    parser.add_argument("--data-dir", default="data/raw/rcaeval")
    parser.add_argument(
        "--cases-index",
        default="data/raw/rcaeval/cases.parquet",
    )
    parser.add_argument("--dataset", default="RE3-OB")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument(
        "--checkpoint",
        default="data/checkpoints/benchmark.sqlite",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a matching in-progress report at --output",
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--raw-prompt-max-chars", type=int, default=12_000)
    args = parser.parse_args()

    output_path = Path(args.output)
    report = run_benchmark(
        _load_model_factory(args.model_factory),
        data_dir=args.data_dir,
        cases_index_path=args.cases_index,
        dataset=args.dataset,
        case_ids=args.cases,
        checkpoint_path=args.checkpoint,
        progress_path=output_path,
        resume=args.resume,
        model_label=args.model_label,
        max_retries=args.max_retries,
        raw_prompt_max_chars=args.raw_prompt_max_chars,
    )
    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "dataset": report.dataset,
                "model_label": report.model_label,
                "case_count": len(report.case_ids),
                "output": str(output_path),
                "summaries": {
                    name: asdict(summary)
                    for name, summary in report.summaries.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
