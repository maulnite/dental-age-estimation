import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dental_age.data import assign_folds, group_candidates, load_development, resolve_image, validate_partitions
from dental_age.metrics import age_bins
from dental_age.provenance import file_hash


def test_near_duplicate_edges_form_transitive_components():
    frame = pd.DataFrame({"sample_id":["a", "b", "c", "d"]})
    groups = group_candidates(frame, [("a","b"),("b","c"),("missing","d")])
    assert groups.iloc[0] == groups.iloc[1] == groups.iloc[2]
    assert groups.iloc[3] != groups.iloc[0]


def test_grouped_stratification_is_reproducible_and_disjoint():
    frame = pd.DataFrame({"sample_id":[f"s{i}" for i in range(140)],
                          "sha256":[f"h{i}" for i in range(140)],
                          "source":["fkg_ub", "iium"]*70,
                          "age_years":[15,25,35,50,65]*28})
    frame["age_bin"] = age_bins(frame.age_years)
    frame["group_id"] = group_candidates(frame, [("s0","s1"),("s1","s2")])
    frame["fold"] = assign_folds(frame, 7, 20260903)
    np.testing.assert_array_equal(frame.fold, assign_folds(frame, 7, 20260903))
    validate_partitions(frame, "fold")
    assert frame.loc[:2,"fold"].nunique() == 1


def test_leakage_rejected():
    frame = pd.DataFrame({"sample_id":["a","b"], "sha256":["h1","h2"],
                          "group_id":["g","g"], "fold":[0,1]})
    with pytest.raises(ValueError, match="Leakage"):
        validate_partitions(frame, "fold")


def make_manifest(tmp_path, holdout=False):
    frame = pd.DataFrame({"sample_id":[f"s{i}" for i in range(5)],
                          "sha256":[f"h{i}" for i in range(5)],
                          "group_id":[f"g{i}" for i in range(5)], "cv_fold":range(5),
                          "outer_fold":[1]*5, "role":["development"]*5})
    if holdout:
        frame.loc[0,"outer_fold"] = 0
        frame.loc[0,"role"] = "historical_holdout"
    path = tmp_path/"development.csv"
    frame.to_csv(path,index=False)
    (tmp_path/"audit-summary.json").write_text(json.dumps({"development":5,
          "data_root":str(tmp_path), "files":{"development.csv":file_hash(path)}}))
    return path


def test_holdout_rows_rejected_even_with_matching_manifest_hash(tmp_path):
    make_manifest(tmp_path, holdout=True)
    with pytest.raises(ValueError, match="Historical holdout"):
        load_development(tmp_path, verify_images=False)


def test_manifest_tampering_rejected(tmp_path):
    path = make_manifest(tmp_path)
    path.write_text(path.read_text().replace("development", "changed",1))
    with pytest.raises(ValueError, match="changed after preparation"):
        load_development(tmp_path, verify_images=False)


def test_image_resolver_rejects_paths_outside_dataset(tmp_path):
    root = tmp_path/"dataset"
    root.mkdir()
    (tmp_path/"outside.jpg").write_bytes(b"outside")
    with pytest.raises(FileNotFoundError):
        resolve_image(root, "../../outside.jpg", "missing")

