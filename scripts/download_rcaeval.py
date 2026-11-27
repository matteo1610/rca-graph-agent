from pathlib import Path

from huggingface_hub import snapshot_download


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw" / "rcaeval"


def main() -> None:
    local_dir = snapshot_download(
        repo_id="phamquiluan/RCAEval",
        repo_type="dataset",
        allow_patterns=["re3ob_*", "cases.parquet", "README.md"],
        local_dir=str(DATA_DIR),
    )
    print(f"Downloaded RE3-OB subset to {local_dir}")


if __name__ == "__main__":
    main()
