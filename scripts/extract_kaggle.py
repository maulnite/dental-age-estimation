"""Extract only the combined cohort; record downloaded archive identity."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.provenance import file_hash, utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="data/downloads/dental-riset.zip")
    parser.add_argument("--destination", default="data/raw/kaggle")
    args = parser.parse_args()
    archive, destination = Path(args.archive), Path(args.destination).resolve()
    if destination.exists():
        raise SystemExit("Extraction destination already exists; refusing to overwrite")
    selected = []
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            parts = Path(info.filename).parts
            if not parts or parts[0] != "fkg-ub-iium-panoramic-full":
                continue
            if len(parts) < 2 or (parts[1] != "combined" and parts[1] != "README.md"):
                continue
            target = (destination / info.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Archive path escapes destination")
            selected.append(info)
        if not selected:
            raise SystemExit("No combined dataset found in archive")
        destination.mkdir(parents=True)
        for info in selected:
            bundle.extract(info, destination)
    record = {
        "downloaded_at": utc_now(), "provider": "kaggle",
        "dataset": "orieabyanmaulana/dental-riset",
        "url": "https://www.kaggle.com/datasets/orieabyanmaulana/dental-riset",
        "archive_sha256": file_hash(archive), "archive_bytes": archive.stat().st_size,
        "extracted_entries": len(selected),
        "hf_equivalence": "not verified against inaccessible HF revision",
        "hf_attempt": {"repo": "dental-research-filkom/fkg-ub-iium-panoramic-full", "status": "404 with current hf-orie token"},
    }
    source = Path("data/source-info/source.json")
    source.parent.mkdir(parents=True, exist_ok=True)
    write_json(source, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
