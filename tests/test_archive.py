import hashlib
import json
from pathlib import Path


def test_notebook_archive_has_no_outputs_or_attachments():
    root = Path(__file__).resolve().parents[1]
    records = json.loads((root/"notebooks/manifest.json").read_text())
    assert len(records) == 21
    for record in records:
        path = root/"notebooks/archive"/record["notebook"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["archive_sha256"]
        notebook = json.loads(path.read_text())
        assert all(not c.get("outputs") and not c.get("attachments") for c in notebook["cells"])
        original = root/"reference-notebook"/record["notebook"]
        if original.exists():
            assert hashlib.sha256(original.read_bytes()).hexdigest() == record["original_sha256"]

