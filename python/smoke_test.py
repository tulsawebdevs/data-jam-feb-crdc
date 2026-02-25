from __future__ import annotations

import csv
from pathlib import Path


def count_rows(csv_path: Path, limit: int = 5) -> tuple[int, list[list[str]]]:
    preview: list[list[str]] = []
    row_count = 0

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            row_count += 1
            if len(preview) < limit:
                preview.append(row)

    return row_count, preview


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base_path = Path(repo_root / "data" / "raw")
    sch_dir = base_path / "SCH"
    lea_dir = base_path / "LEA"

    sch_files = sorted(sch_dir.glob("*.csv"))
    lea_files = sorted(lea_dir.glob("*.csv"))

    if not sch_files and not lea_files:
        raise SystemExit("No CSV datasets found under SCH/ or LEA/.")

    sample_file = sch_files[0] if sch_files else lea_files[0]
    rows, preview = count_rows(sample_file)

    print("Python smoke test: OK")
    print(f"Repository root: {base_path}")
    print(f"SCH files: {len(sch_files)}")
    print(f"LEA files: {len(lea_files)}")
    print(f"Sample file: {sample_file.relative_to(base_path)}")
    print(f"Total rows (including header): {rows}")
    print("Preview (first up to 5 rows):")
    for row in preview:
        print(f"  {row}")


if __name__ == "__main__":
    main()
