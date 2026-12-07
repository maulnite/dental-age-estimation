import runpy
from pathlib import Path

import pytest

from dental_age.provenance import file_hash

verify_sources=runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/publish_recovery.py"))["verify_sources"]


def test_changed_checkpoint_is_rejected_before_publication(tmp_path):
    prediction=tmp_path/"predictions.csv"
    checkpoint=tmp_path/"model.pt"
    prediction.write_bytes(b"frozen predictions")
    checkpoint.write_bytes(b"frozen model")
    report={"recovered_oof_files":{"predictions.csv":file_hash(prediction)},
            "checkpoint_files":[{"path":"model.pt","sha256":file_hash(checkpoint)}]}
    assert verify_sources(tmp_path,report)==2
    checkpoint.write_bytes(b"changed model")
    with pytest.raises(ValueError,match="changed after verification"):
        verify_sources(tmp_path,report)


def test_recovery_manifest_cannot_reference_files_outside_root(tmp_path):
    source=tmp_path/"source"
    source.mkdir()
    outside=tmp_path/"outside.pt"
    outside.write_bytes(b"outside model")
    report={"recovered_oof_files":{},"checkpoint_files":[{"path":"../outside.pt","sha256":file_hash(outside)}]}
    with pytest.raises(ValueError,match="changed after verification"):
        verify_sources(source,report)
