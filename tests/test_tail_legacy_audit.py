"""Parity with immutable notebook guardrails and actual Grad-CAM lookup names."""
import ast
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


def auditor():
    spec = importlib.util.spec_from_file_location("audit_tail_test", "scripts/audit_tail_legacy.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ): spec.loader.exec_module(module)
    return module


def test_static_source_audit_traces_the_actual_final_checkpoint_lookup():
    facts = auditor().source_facts()
    assert len(facts) == 2
    staged = facts["08g1-staged-tail-specialization-guardrails-gradcam"]
    assert staged["configuration_constants"]["SPECIALIST_BACKBONE_LR"] == 8e-6
    assert staged["gradcam_checkpoint_lookup"] == "CHECKPOINT_PATHS[fold], populated from final_path"
    assert staged["historical_tail_starts_at_30"]


def test_guardrail_replay_matches_the_supplied_notebook():
    n = json.loads(Path("notebooks/archive/08g1-staged-tail-specialization-guardrails-gradcam.ipynb").read_text())
    namespace = {}
    for node in ast.parse("".join(n["cells"][27]["source"])).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try: namespace[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError): pass
    fn = next(node for node in ast.parse("".join(n["cells"][35]["source"])).body
        if isinstance(node, ast.FunctionDef) and node.name == "specialist_candidate_is_safe")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "notebook-guard", "exec"), namespace)
    module = auditor()
    rng = np.random.default_rng(20260903)
    base = {"MAE": 3., "RMSE": 4., "MacroMAE": 4., "R2": .9, "prediction_std": 13.}
    for _ in range(100):
        candidate = {k: v+float(rng.normal(0, .4)) for k, v in base.items()}
        safe, checks = namespace["specialist_candidate_is_safe"](candidate, base)
        actual = module.guard(candidate, base)
        assert actual == checks and all(actual.values()) == safe
