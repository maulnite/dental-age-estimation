"""Training-only CPU audit of actual augmented tensors; no image uploads."""
import copy

import numpy as np
import torch

from .cross_site_audit import select_rows
from .representation import RepresentationDataset
from .style_augmentation import StyleDataset, STYLE, style_parameters


def augmentation_audit(frame, root, recipe):
    selected = select_rows(frame)
    baseline = RepresentationDataset(selected, root, "dualview_320", True)
    evaluation = RepresentationDataset(selected, root, "dualview_320", False)
    identity = copy.deepcopy(STYLE)
    identity.update(brightness=[1.,1.], contrast=[1.,1.], gamma=[1.,1.], gamma_probability=0.)
    identity_data = StyleDataset(selected, root, "dualview_320", True, identity, recipe["seed"], 1)
    augmented = StyleDataset(selected, root, "dualview_320", True, STYLE, recipe["seed"], 1)
    eval_data = StyleDataset(selected, root, "dualview_320", False, STYLE, recipe["seed"])
    saved_rng = torch.get_rng_state()
    deltas = []
    try:
        # Seed only the CPU diagnostic stream; restore the caller, including GPU independence.
        torch.set_rng_state(torch.Generator().manual_seed(recipe["seed"]).get_state())
        for i in range(len(selected)):
            before = torch.get_rng_state()
            base = baseline[i]["image"]
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            identical = identity_data[i]["image"]
            assert torch.equal(base, identical) and torch.equal(after, torch.get_rng_state())
            torch.set_rng_state(before)
            styled = augmented[i]["image"]
            assert torch.equal(after, torch.get_rng_state())
            assert styled.shape == base.shape == (2,3,320,640) and torch.isfinite(styled).all()
            assert not torch.equal(base, styled)
            state = torch.get_rng_state()
            assert torch.equal(evaluation[i]["image"], eval_data[i]["image"])
            assert torch.equal(state, torch.get_rng_state())
            assert style_parameters(selected.iloc[i].sample_id, 1) != style_parameters(selected.iloc[i].sample_id, 2)
            deltas.append(float((base-styled).abs().mean()))
    finally:
        torch.set_rng_state(saved_rng)
    return {"all_passed": True, "seed": recipe["seed"], "training_only_rows": len(selected), "rows_per_age_bin": 2,
        "evaluation_tensors_and_rng_bitwise_equal": True, "identity_style_tensors_bitwise_equal": True,
        "baseline_affine_autocontrast_rng_unchanged": True, "all_augmented_rows_changed_and_finite": True,
        "epoch_specific_parameters_verified": True, "shape_per_image": [2,3,320,640],
        "normalized_mean_abs_change": {"minimum": min(deltas), "mean": float(np.mean(deltas)), "maximum": max(deltas)},
        "radiographs_uploaded": False}
