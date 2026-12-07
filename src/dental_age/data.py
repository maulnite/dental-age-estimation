"""Reconstruct historical cleaning and splits, failing on source drift."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from .metrics import age_bins
from .provenance import environment, file_hash, git_state, utc_now, write_json


def load_config(path):
    with Path(path).open() as stream:
        return yaml.safe_load(stream)


def group_candidates(frame, pairs):
    parent = {sid: sid for sid in frame.sample_id.astype(str)}

    def find(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    for a, b in pairs:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    return frame.sample_id.astype(str).map(find)


def assign_folds(frame, splits, seed):
    fold = np.full(len(frame), -1, dtype=int)
    stratification = frame.source.astype(str) + "__" + frame.age_bin.astype(str)
    cv = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    for k, (_, index) in enumerate(cv.split(np.zeros(len(frame)), stratification, frame.group_id)):
        fold[index] = k
    if (fold < 0).any():
        raise ValueError("Unassigned rows")
    return fold


def validate_partitions(frame, column):
    if frame.sample_id.duplicated().any() or frame.sha256.duplicated().any():
        raise ValueError("Duplicate sample IDs or exact SHA-256 in cleaned cohort")
    for group in ["group_id", "sha256"]:
        if frame.groupby(group)[column].nunique().gt(1).any():
            raise ValueError(f"Leakage: {group} crosses {column}")


def resolve_image(root, file_name, sample_id):
    root = Path(root).resolve()
    candidates = [root / "combined" / str(file_name).replace("\\", "/"),
                  root / "combined/images" / Path(str(file_name).replace("\\", "/")).name,
                  root / "combined/images" / f"{sample_id}.jpg"]
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate.relative_to(root).as_posix()
    raise FileNotFoundError(f"Image not found inside data root: {sample_id}")


def verify_image(item):
    path, expected = item
    actual = file_hash(path)
    if actual != expected:
        raise ValueError(f"Image SHA-256 differs from metadata: {path.name}")
    with Image.open(path) as image:
        image.load()
        width, height = image.size
    return actual, width, height


def prepare_data(config, output):
    root, output = Path(config["data_root"]), Path(output)
    if output.exists():
        raise FileExistsError(f"Prepared directory already exists: {output}; choose a new output")
    source = json.loads(Path(config["source_record"]).read_text())
    metadata_path = root / "combined/metadata.csv"
    meta = pd.read_csv(metadata_path)
    required = {"sample_id", "file_name", "source", "age_years", "sha256"}
    if not required.issubset(meta):
        raise ValueError(f"Missing columns: {required - set(meta)}")
    if meta[list(required)].isna().any().any() or meta.sample_id.duplicated().any():
        raise ValueError("Missing required values or duplicate sample_id")
    if not np.isfinite(meta.age_years).all() or not meta.sha256.str.fullmatch(r"[a-f0-9]{64}").all():
        raise ValueError("Malformed target or SHA-256")
    if set(meta.source) != {"fkg_ub", "iium"}:
        raise ValueError("Unexpected source labels")
    expected = config["expected"]
    if len(meta) != expected["raw"]:
        raise ValueError(f"Raw size drift: {len(meta)} != {expected['raw']}")
    meta["image_path"] = [resolve_image(root, fn, sid) for fn, sid in zip(meta.file_name, meta.sample_id)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(verify_image, [(root / p, h) for p, h in zip(meta.image_path, meta.sha256)]))
    # Fingerprint all raw rows in original order, not only the retained images.
    image_digest = hashlib.sha256("\n".join(f"{s}:{v[0]}" for s, v in zip(meta.sample_id, verified)).encode()).hexdigest()
    v2 = meta.loc[meta.age_years >= config["minimum_age"]].drop_duplicates("sha256", keep="first").copy().reset_index(drop=True)
    found = sorted(set(v2.sample_id) & set(config["exclude_ids"]))
    v3 = v2.loc[~v2.sample_id.isin(config["exclude_ids"])].copy().reset_index(drop=True)
    if len(v2) != expected["clean_v2"] or len(v3) != expected["clean_v3"] or found != sorted(config["exclude_ids"]):
        raise ValueError("CLEAN V2/V3 counts or QC exclusion membership drifted")
    for frame in [v2, v3]:
        frame["group_id"] = group_candidates(frame, config["near_duplicate_pairs"])
        frame["age_bin"] = age_bins(frame.age_years)
    v2["outer_fold"] = assign_folds(v2, 7, 42)
    v2["role"] = "train"
    v2.loc[v2.outer_fold == 0, "role"] = "historical_test"
    v2.loc[v2.outer_fold == 1, "role"] = "validation"
    v3["outer_fold"] = assign_folds(v3, 7, 20260903)
    v3["role"] = np.where(v3.outer_fold == 0, "historical_holdout", "development")
    dev = v3.loc[v3.role == "development"].copy().reset_index(drop=True)
    if len(dev) != expected["development"] or len(v3) - len(dev) != expected["holdout"]:
        raise ValueError(f"Historical cohort mismatch: development={len(dev)}, holdout={len(v3)-len(dev)}; audit sklearn/version before proceeding")
    dev["cv_fold"] = assign_folds(dev, 5, 20260903 + 707)
    validate_partitions(v2, "outer_fold")
    validate_partitions(v3, "outer_fold")
    validate_partitions(dev, "cv_fold")
    output.mkdir(parents=True, exist_ok=False)
    columns = ["sample_id", "source", "age_years", "sha256", "image_path", "group_id", "age_bin", "outer_fold", "role"]
    v2[columns].to_csv(output / "legacy01_cleanv2.csv", index=False)
    v3[columns].to_csv(output / "cleanv3_all_roles.csv", index=False)
    dev[columns + ["cv_fold"]].to_csv(output / "development.csv", index=False)
    write_json(output / "data-config.json", config)
    summary = {
        "created_at": utc_now(), "source": source, "git": git_state(),
        "environment": environment(), "data_root": str(root.resolve()),
        "metadata_sha256": file_hash(metadata_path), "ordered_raw_image_digest": image_digest,
        "raw_rows": len(meta), "verified_images": len(verified), "clean_v2": len(v2),
        "clean_v3": len(v3), "development": len(dev), "historical_holdout": len(v3)-len(dev),
        "historical_membership": "reconstructed from the recipe; compare the manifest digest with docs/recovery-verification.json for independent historical confirmation",
        "group_leakage": 0, "exact_hash_leakage": 0,
        "split_counts": {str(k): int(v) for k,v in dev.cv_fold.value_counts().sort_index().items()},
        "sources": {str(k): int(v) for k,v in v3.source.value_counts().items()},
        "files": {p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    write_json(output / "audit-summary.json", summary)
    return summary


def load_development(prepared, verify_images=True):
    """Only a hashed, exclusively development-role manifest can enter training."""
    prepared = Path(prepared)
    audit = json.loads((prepared / "audit-summary.json").read_text())
    manifest = prepared / "development.csv"
    if file_hash(manifest) != audit["files"]["development.csv"]:
        raise ValueError("Development manifest changed after preparation")
    frame = pd.read_csv(manifest)
    if set(frame.role) != {"development"} or (frame.outer_fold == 0).any():
        raise ValueError("Historical holdout row in development manifest")
    if len(frame) != audit["development"] or set(frame.cv_fold) != set(range(5)):
        raise ValueError("Incomplete development fold coverage")
    validate_partitions(frame, "cv_fold")
    root = Path(audit["data_root"])
    if verify_images:
        for row in frame.itertuples():
            path = (root / row.image_path).resolve()
            if not path.is_relative_to(root.resolve()) or file_hash(path) != row.sha256:
                raise ValueError(f"Source image drift or invalid path: {row.sample_id}")
    return frame, root, audit
