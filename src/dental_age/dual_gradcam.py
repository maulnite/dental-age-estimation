"""Grad-CAM through the ordinary shared-backbone forward; private images only."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, images):
    if images.ndim != 5 or images.shape[:2] != (1, 2): raise ValueError("Explain one global/local pair")
    model.eval()
    activations = []
    def capture(module, args, result): activations.append(result)
    handle = model.backbone.stages[-1].register_forward_hook(capture)
    try:
        with torch.enable_grad():
            prediction = model(images)
            if len(activations) != 2 or any(x.ndim != 4 for x in activations): raise ValueError("Expected two shared spatial activations")
            gradients = torch.autograd.grad(prediction.sum(), activations)
            maps = []
            for spatial, gradient in zip(activations, gradients):
                cam = (gradient.mean(dim=(-2, -1), keepdim=True)*spatial).sum(dim=1, keepdim=True).relu()
                cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                maximum = cam.max()
                maps.append((cam/maximum if maximum > 0 else cam).detach().cpu().numpy())
            return float(prediction.detach().cpu()[0]), maps
    finally:
        handle.remove()


def spatial_stats(cam):
    cam = np.asarray(cam, dtype=float)
    if cam.ndim != 2 or not np.isfinite(cam).all() or (cam < 0).any(): raise ValueError("Invalid CAM")
    h, w = cam.shape
    total = cam.sum()
    if total <= 0: return {"degenerate": True, "border_fraction": None, "central_fraction": None}
    yy, xx = np.indices(cam.shape)
    border = (xx < .1*w)|(xx >= .9*w)|(yy < .1*h)|(yy >= .9*h)
    central = (xx >= .2*w)&(xx < .8*w)&(yy >= .2*h)&(yy < .8*h)
    peak = np.unravel_index(cam.argmax(), cam.shape)
    return {"degenerate": False, "border_fraction": float(cam[border].sum()/total),
        "central_fraction": float(cam[central].sum()/total), "peak_x_norm": float(peak[1]/max(1, w-1)),
        "peak_y_norm": float(peak[0]/max(1, h-1))}


def select_cases(frame, per_bin=2):
    rows = []
    for age_bin in frame.age_bin.drop_duplicates():
        part = frame.loc[frame.age_bin == age_bin].copy()
        part["selection_hash"] = part.sample_id.map(lambda x: hashlib.sha256(("tail-cam-v1|"+str(x)).encode()).hexdigest())
        rows.append(part.sort_values("selection_hash").head(per_bin).drop(columns="selection_hash"))
    import pandas as pd
    return pd.concat(rows, ignore_index=True)


def private_panels(model, dataset, frame, device, folder, model_fold=0):
    """Fixed hash-selected examples; never publish panels or path/identity tables."""
    folder = Path(folder)
    if not folder.resolve().is_relative_to(Path.cwd().resolve()/"runs"): raise ValueError("Private panels must remain in ignored runs/")
    folder.mkdir(parents=True, exist_ok=False)
    if not frame.cv_fold.eq(model_fold).all(): raise ValueError("Grad-CAM checkpoint/scoring fold mismatch")
    import os
    os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    lookup = {sid: i for i, sid in enumerate(dataset.frame.sample_id)}
    records = []
    for index, row in select_cases(frame).iterrows():
        images = dataset[lookup[row.sample_id]]["image"].unsqueeze(0).to(device)
        prediction, maps = gradcam(model, images)
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
        for branch, ax in enumerate(axes):
            pixels = images[0, branch].detach().cpu().permute(1, 2, 0).numpy()
            pixels = np.clip(pixels*np.array([.229, .224, .225])+np.array([.485, .456, .406]), 0, 1)
            ax.imshow(pixels)
            ax.imshow(maps[branch], cmap="magma", alpha=.4, vmin=0, vmax=1)
            ax.set_title("Global" if branch == 0 else "Local dental view")
            ax.axis("off")
        fig.tight_layout()
        case = f"case_{index+1:02d}"
        fig.savefig(folder/f"{case}.png", dpi=120)
        plt.close(fig)
        for branch, cam in zip(["global", "local"], maps):
            records.append({"case": case, "sample_id": row.sample_id, "fold": model_fold, "branch": branch,
                "prediction_fp32": prediction, **spatial_stats(cam)})
    pd.DataFrame(records).to_csv(folder/"private-case-metadata.csv", index=False)
    aggregate = []
    for branch in ["global", "local"]:
        valid = [r for r in records if r["branch"] == branch and not r["degenerate"]]
        aggregate.append({"branch": branch, "cases": len(records)//2, "nondegenerate_cases": len(valid),
            "mean_border_fraction": float(np.mean([r["border_fraction"] for r in valid])) if valid else None,
            "mean_central_fraction": float(np.mean([r["central_fraction"] for r in valid])) if valid else None})
    return aggregate
