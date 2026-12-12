"""Training-only numerical parity audit against the Notebook 04 normalization."""
import numpy as np
import cv2
from PIL import Image
import torch

from .cross_site_audit import select_rows
from .intensity_normalization import NormalizedDataset, normalize_image, normalized_views, runtime
from .representation import RepresentationDataset, crop_bbox, letterbox


def reference_image(image):
    gray = np.array(image.convert("L"))
    lo, hi = np.percentile(gray, [1, 99])
    if hi <= lo:
        scaled = gray.copy()
    else:
        scaled = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0, 1)
        scaled = (scaled * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(scaled)
    rgb = np.stack([enhanced] * 3, axis=-1)
    return Image.fromarray(rgb)


def preprocessing_audit(frame, root, recipe):
    selected = select_rows(frame)
    baseline = RepresentationDataset(selected,root,"dualview_320",True)
    training = NormalizedDataset(selected,root,"dualview_320",True)
    evaluation = NormalizedDataset(selected,root,"dualview_320",False)
    saved_rng = torch.get_rng_state()
    deltas = []
    try:
        torch.set_rng_state(torch.Generator().manual_seed(recipe["seed"]).get_state())
        for i,row in enumerate(selected.itertuples()):
            with Image.open(root/row.image_path) as raw:
                reference = reference_image(raw)
                actual = normalize_image(raw)
                assert np.array_equal(np.asarray(reference),np.asarray(actual))
                expected = [letterbox(reference,320,640),letterbox(reference.crop(crop_bbox(raw)),320,640)]
                prepared = normalized_views(raw,"dualview_320")
                assert all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(expected,prepared))
            before = torch.get_rng_state()
            base = baseline[i]["image"]
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            normalized = training[i]["image"]
            assert torch.equal(after,torch.get_rng_state())
            assert normalized.shape == base.shape == (2,3,320,640) and torch.isfinite(normalized).all()
            assert not torch.equal(base,normalized)
            state = torch.get_rng_state()
            eval_tensor = evaluation[i]["image"]
            assert torch.equal(eval_tensor,evaluation[i]["image"])
            assert torch.equal(eval_tensor,torch.stack([evaluation.tail(image) for image in expected]))
            assert torch.equal(state,torch.get_rng_state())
            deltas.append(float((base-normalized).abs().mean()))
    finally:
        torch.set_rng_state(saved_rng)
    return {"all_passed":True,"seed":recipe["seed"],"training_only_rows":len(selected),"rows_per_age_bin":2,
        "notebook_pixel_parity":True,"raw_crop_coordinates_preserved":True,
        "baseline_affine_autocontrast_rng_unchanged":True,"evaluation_replay_bitwise_equal":True,
        "evaluation_matches_manual_reference":True,"all_normalized_rows_changed_and_finite":True,
        "shape_per_image":[2,3,320,640],"per_original_image_only":True,"runtime":runtime(),
        "normalized_mean_abs_change":{"minimum":min(deltas),"mean":float(np.mean(deltas)),"maximum":max(deltas)},
        "radiographs_uploaded":False}
