"""Read-only dual-view diagnostics; no optimizer or checkpoint selection."""
from contextlib import nullcontext
import hashlib

import numpy as np
import pandas as pd
import torch

LAYERS = ["backbone.stem", *[f"backbone.stages.{i}" for i in range(4)],
          "backbone.norm_pre", "backbone.head.global_pool", "backbone.head.norm",
          "backbone.head.fc", "backbone", "head.0", "head.2"]


def select_rows(frame):
    """Two per observed age bin, source TRAIN only, prediction-independent order."""
    train = frame.loc[frame.source.eq("iium") & frame.cv_fold.ne(0)].copy()
    if train.sample_id.duplicated().any():
        raise ValueError("Duplicate diagnostic sample")
    train["audit_order"] = train.sample_id.map(
        lambda value: hashlib.sha256(f"cross-site-audit-v1|{value}".encode()).hexdigest())
    strata = list(train.groupby("age_bin", sort=True, observed=True))
    if len(strata) != 6 or any(len(group) < 2 for _, group in strata):
        raise ValueError("Require six IIUM training age strata")
    return pd.concat([group.sort_values("audit_order").head(2) for _, group in strata]).drop(columns="audit_order")


def feature_stats(array):
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("Require finite per-image feature matrix")
    variation = array.std(axis=0)
    return {"shape": list(array.shape), "mean_coordinate_std": float(variation.mean()),
            "max_coordinate_std": float(variation.max()),
            "varying_coordinates_above_1e_minus6": int((variation > 1e-6).sum()),
            "rms": float(np.sqrt(np.mean(array ** 2)))}


def dual_trace(model, images, batch_size=2, amp=False, layers=LAYERS):
    """Separate the two backbone calls; never confuse view differences with image variation."""
    modules = dict(model.named_modules())
    if any(name not in modules for name in layers):
        raise ValueError("Missing trace layer")
    collected, counts, handles = {}, {}, []

    def capture(name, pre=False):
        def hook(module, args, output=None):
            value = args[0] if pre else output
            if not torch.is_tensor(value):
                raise ValueError("Expected tensor activation")
            value = value.detach()
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite traced activation")
            calls = counts.get(name, 0)
            expected = 2 if name.startswith("backbone") else 1
            if calls >= expected:
                raise ValueError("Unexpected repeated module call")
            counts[name] = calls + 1
            branch = ["global", "local"][calls] if expected == 2 else "fused"
            if value.ndim == 4:
                value = value.float().mean(dim=(2, 3))
            if value.ndim == 1:
                value = value[:, None]
            if value.ndim != 2:
                raise ValueError("Expected rank-2 or spatial rank-4 activation")
            collected.setdefault(name + "/" + branch, []).append(value.cpu().numpy().copy())
        return hook

    model.eval()
    try:
        for name in layers:
            handles.append(modules[name].register_forward_hook(capture(name)))
        handles.append(model.head[0].register_forward_pre_hook(capture("fused_input", True)))
        with torch.no_grad():
            for part in images.split(batch_size):
                counts.clear()
                with torch.autocast(device_type="cuda", dtype=torch.float16) if amp else nullcontext():
                    result = model(part)
                if any(counts.get(name) != (2 if name.startswith("backbone") else 1)
                       for name in [*layers, "fused_input"]):
                    raise ValueError("Incomplete branch trace")
                collected.setdefault("prediction/fused", []).append(result.float().cpu().numpy().reshape(-1, 1))
    finally:
        for handle in handles:
            handle.remove()
    arrays = {name: np.concatenate(parts) for name, parts in collected.items()}
    if any(len(array) != len(images) for array in arrays.values()):
        raise ValueError("Trace row order/count differs")
    for array in arrays.values():
        feature_stats(array)
    return arrays


def optimizer_check(state, history, specification, standardization):
    epoch = int(state["epoch"])
    rows = history.loc[history.epoch <= epoch]
    expected_steps = int(rows.optimizer_updates.sum())
    optimizer = state["optimizer"]
    steps = sorted(set(int(value["step"]) for value in optimizer["state"].values()))
    if steps != [expected_steps]:
        raise ValueError("Checkpoint AdamW steps disagree with history")
    groups = optimizer["param_groups"]
    if len(groups) != len(specification) or len(optimizer["state"]) != sum(len(g["params"]) for g in groups):
        raise ValueError("Incomplete optimizer state")
    group_records = []
    for group, spec in zip(groups, specification):
        if (group["name"] != spec["name"] or len(group["params"]) != len(spec["parameters"])
                or group["weight_decay"] != spec["weight_decay"]
                or group["betas"] != tuple(spec["betas"]) or group["eps"] != spec["eps"]
                or group["initial_lr"] != spec["initial_lr"]
                or not np.isclose(group["lr"], rows.iloc[-1][group["name"]+"_lr"], rtol=1e-12, atol=0)):
            raise ValueError("Optimizer group changed")
        group_records.append({key: group[key] for key in ["name", "lr", "initial_lr", "weight_decay"]})
    if state["scheduler"]["last_epoch"] != epoch:
        raise ValueError("Scheduler epoch differs")
    for name in ["mean", "std"]:
        if float(state["model"]["age_"+name]) != float(np.float32(standardization[name])):
            raise ValueError("Checkpoint age buffers are not source-training statistics")
    return {"epoch": epoch, "optimizer_updates": expected_steps, "amp_skips": int(rows.amp_skips.sum()),
            "adamw_step_values": steps, "groups": group_records, "scaler": state["scaler"],
            "source_standardization": standardization, "source_age_buffers_verified": True}


def prediction_stats(frame):
    values = frame.prediction.to_numpy(dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid prediction vector")
    return {"n": len(frame), "mae": float(np.abs(values-frame.age_years.to_numpy()).mean()),
            "prediction_std": float(values.std()), "min": float(values.min()), "max": float(values.max())}
