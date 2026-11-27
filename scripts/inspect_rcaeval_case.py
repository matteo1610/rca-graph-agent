from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "raw" / "rcaeval"
DEFAULT_CASE = "re3ob_adservice_f3_1"


def load_table(case_dir: Path, stem: str) -> tuple[Path, pd.DataFrame]:
    readers = {
        ".parquet": pd.read_parquet,
        ".csv": pd.read_csv,
        ".json": pd.read_json,
    }
    for suffix, reader in readers.items():
        path = case_dir / f"{stem}{suffix}"
        if path.is_file():
            return path, reader(path)
    expected = ", ".join(f"{stem}{suffix}" for suffix in readers)
    raise FileNotFoundError(f"No {stem} table found in {case_dir} (expected {expected})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load and summarize telemetry and ground-truth labels for one RCAEval case."
    )
    parser.add_argument("--case", default=DEFAULT_CASE, help="Case directory name")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    case_dir = args.data_dir / args.case
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")

    inject_time_path = case_dir / "inject_time.txt"
    inject_time = int(inject_time_path.read_text(encoding="utf-8").strip())

    for stem in ("metrics", "logs", "traces"):
        path, frame = load_table(case_dir, stem)
        print(f"{stem}: {path.name}, {len(frame):,} rows x {len(frame.columns)} columns")
        print(f"  columns: {', '.join(map(str, frame.columns))}")
        if not frame.empty:
            print(frame.head(2).to_string(index=False, max_cols=8, max_colwidth=100))

    index_path = args.data_dir / "cases.parquet"
    index = pd.read_parquet(index_path)
    required_labels = {"case", "root_cause_service", "fault", "fault_description"}
    missing_labels = required_labels.difference(index.columns)
    if missing_labels:
        raise ValueError(f"{index_path} is missing label columns: {sorted(missing_labels)}")

    case_labels = index.loc[index["case"].eq(args.case), sorted(required_labels)]
    if len(case_labels) != 1:
        raise ValueError(
            f"Expected exactly one ground-truth row for {args.case!r}, found {len(case_labels)}"
        )

    print(f"inject_time: {inject_time} ({inject_time_path.name})")
    print(f"ground truth ({index_path.name}):")
    print(case_labels.to_string(index=False))


if __name__ == "__main__":
    main()
