"""Create reviewable, output-free notebook references without changing originals."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "notebooks/archive"
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for original in sorted((root / "reference-notebook").glob("*.ipynb")):
        notebook = json.loads(original.read_text())
        cells = []
        for cell in notebook["cells"]:
            clean = {
                "cell_type": cell["cell_type"],
                "metadata": {},
                "source": cell.get("source", []),
            }
            if cell["cell_type"] == "code":
                clean.update(execution_count=None, outputs=[])
            cells.append(clean)
        sanitized = {
            "cells": cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 4,
        }
        target = destination / original.name
        target.write_text(json.dumps(sanitized, ensure_ascii=False, indent=1) + "\n")
        records.append({
            "notebook": original.name,
            "original_sha256": sha256(original),
            "archive_sha256": sha256(target),
            "cells": len(cells),
            "original_bytes": original.stat().st_size,
            "archive_bytes": target.stat().st_size,
            "executed_code_cells": sum(
                c.get("execution_count") is not None for c in notebook["cells"]
            ),
        })
    if not records:
        raise SystemExit("No reference-notebook/*.ipynb files found")
    (root / "notebooks/manifest.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    print(f"Archived {len(records)} notebooks; originals unchanged.")


if __name__ == "__main__":
    main()

