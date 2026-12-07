"""A bounded, checkpointed development baseline; no holdout evaluation path."""
import copy
import json
import os
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models as tvm, transforms as T

from .data import load_development
from .metrics import regression_metrics, subgroup_metrics
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .tracking import log_files, start_run


def seed_everything(seed, deterministic):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


class RandomGamma:
    def __call__(self, image):
        if random.random() > 0.6:
            return image
        gamma = random.uniform(0.75, 1.30)
        array = np.asarray(image).astype(np.float32) / 255.0
        return Image.fromarray(np.clip(np.power(array, gamma) * 255, 0, 255).astype(np.uint8))


def transforms(config, train):
    style = config["augmentation"]
    if style not in {"baseline", "style"}:
        raise ValueError(f"Unsupported augmentation: {style}")
    steps = [T.Resize((config["height"], config["width"]))]
    if train:
        strong = style == "style"
        steps.append(T.RandomAffine(
            degrees=4 if strong else 3,
            translate=(0.03, 0.03) if strong else (0.02, 0.02),
            scale=(0.95, 1.05) if strong else (0.97, 1.03), fill=0,
        ))
        if strong:
            steps.extend([T.ColorJitter(brightness=0.25, contrast=0.30), RandomGamma()])
        steps.append(T.RandomAutocontrast(p=0.35 if strong else 0.15))
    steps.extend([T.ToTensor(), T.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])
    return T.Compose(steps)


class DentalDataset(Dataset):
    def __init__(self, frame, root, transform, cache=None):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.cache = cache

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        if self.cache is None:
            with Image.open(self.root / row.image_path) as image:
                x = self.transform(image.convert("RGB"))
        else:
            x = self.transform(self.cache.image(row.sample_id))
        return {"image": x, "age": torch.tensor(float(row.age_years), dtype=torch.float32),
                "sample_id": row.sample_id}


def lds_weights(ages, sigma=2.0, radius=4, alpha=0.5):
    ages = np.asarray(ages, dtype=float)
    if not len(ages) or not np.isfinite(ages).all() or (ages < 0).any():
        raise ValueError("Invalid training ages for LDS")
    index = np.floor(ages).astype(int)
    counts = np.bincount(index, minlength=max(2*radius+1, int(np.ceil(ages.max()))+2)).astype(float)
    x = np.arange(-radius, radius+1)
    kernel = np.exp(-x**2 / (2*sigma**2))
    smooth = np.convolve(counts, kernel/kernel.sum(), mode="same")
    weights = (1.0 / np.maximum(smooth[index], 1e-6))**alpha
    return np.clip(weights / weights.mean(), 0.25, 5.0)


def build_model(config):
    if config["library"] == "torchvision":
        name = config["name"]
        if name not in {"efficientnet_b0", "convnext_tiny", "densenet121"}:
            raise ValueError(name)
        model = getattr(tvm, name)(weights="DEFAULT" if config["pretrained"] else None)
        if name == "efficientnet_b0":
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        elif name == "convnext_tiny":
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
        else:
            model.classifier = nn.Linear(model.classifier.in_features, 1)
        return model
    raise ValueError("Only the verified torchvision baseline is currently implemented. See research-map for later ports.")


def atomic_save(path, state):
    temporary = Path(str(path) + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.no_grad()
def predict(model, loader, device, amp, max_batches=None):
    model.eval()
    rows = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prediction = model(batch["image"].to(device)).reshape(-1)
        rows.extend({"sample_id": sid, "prediction": float(p)} for sid, p in
                    zip(batch["sample_id"], prediction.float().cpu().numpy()))
    return pd.DataFrame(rows)


def train_model(config, smoke=False):
    config = copy.deepcopy(config)
    if config["data"].get("manifest") != "development.csv":
        raise ValueError("Training accepts only the development manifest")
    fold = int(config["validation_fold"])
    if fold not in range(5):
        raise ValueError("Validation fold must be 0..4")
    config["scope"] = "smoke-only" if smoke else "development-baseline"
    if smoke:
        config["training"].update(epochs=1, batch_size=2, num_workers=0, amp_init_scale=128.0)
    settings = config["training"]
    seed = int(config["seed"])
    torch.set_num_threads(settings.get("cpu_threads", 4))
    seed_everything(seed, settings["deterministic"])
    device = torch.device(settings["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(settings["gpu_memory_fraction"], device)
        if torch.cuda.mem_get_info()[0] < 2 * 1024**3:
            raise RuntimeError("Less than 2 GiB free GPU memory; respect existing processes")
    amp = bool(settings["amp"] and device.type == "cuda")
    run_id = uuid.uuid4().hex[:8]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path("runs") / f"{stamp}-{config['name']}-f{fold}-{run_id}"
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", config)
    provenance = {"created_at":utc_now(), "git":git_state(), "environment":environment(),
                  "scope":config["scope"], "run_id":run_id,
                  "device":str(device), "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None}
    write_json(directory / "provenance.json", provenance)
    with start_run(config, directory, "smoke" if smoke else "train", directory.name, run_id) as run:
        write_json(directory / "wandb-run.json", {"id":run.id, "url":run.url})
        frame, root, audit = load_development(config["data"]["prepared_dir"])
        provenance.update(data_audit_sha256=file_hash(Path(config["data"]["prepared_dir"])/"audit-summary.json"),
                          manifest_sha256=audit["files"]["development.csv"])
        write_json(directory / "provenance.json", provenance)
        train = frame.loc[frame.cv_fold != fold].copy()
        val = frame.loc[frame.cv_fold == fold].copy()
        if set(train.group_id) & set(val.group_id):
            raise ValueError("Train/validation group leakage")
        pointer = Path(config["data"]["prepared_dir"]) / "wandb-run.json"
        if pointer.exists() and config["tracking"]["mode"] == "online":
            artifact_ref = json.loads(pointer.read_text()).get("artifact")
            if artifact_ref:
                run.use_artifact(artifact_ref, type="data-provenance")
        torch.hub.set_dir("artifacts/torch-cache")
        model = build_model(config["model"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"], eta_min=settings["min_lr"])
        scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=settings.get("amp_init_scale",65536.0))
        criterion = nn.HuberLoss(delta=settings["huber_delta"])
        cache = None
        if config.get("execution", {}).get("pixel_cache"):
            from .pixel_cache import PixelCache
            cache = PixelCache(config["execution"]["pixel_cache"], frame, config["image"])
            if cache.audit["source_manifest_sha256"] != provenance["manifest_sha256"]:
                raise ValueError("Pixel cache was built from a different development manifest")
            provenance["pixel_cache"] = config["execution"]["pixel_cache"]
            write_json(directory / "provenance.json", provenance)
            cache_artifact = config["execution"]["pixel_cache"].get("artifact")
            if cache_artifact and config["tracking"]["mode"] == "online":
                run.use_artifact(cache_artifact, type="data-provenance")
        train_ds = DentalDataset(train, root, transforms(config["image"], True), cache=cache)
        val_ds = DentalDataset(val, root, transforms(config["image"], False), cache=cache)
        val_loader = DataLoader(val_ds, batch_size=settings["batch_size"], shuffle=False,
                                num_workers=settings["num_workers"], pin_memory=device.type=="cuda",
                                worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
        dummy = regression_metrics(val.age_years.to_numpy(), np.full(len(val), train.age_years.median()))
        write_json(directory / "dummy-validation.json", dummy)
        run.summary.update({"dummy_val_mae":dummy["mae"], "train_n":len(train), "validation_n":len(val),
                            "holdout_evaluated":False, "manifest_sha256":provenance["manifest_sha256"],
                            "git_commit":provenance["git"]["commit"], "scope":config["scope"]})
        best_score, best_epoch, bad_epochs, history = float("inf"), None, 0, []
        max_batches = 2 if smoke else None
        for epoch in range(1, settings["epochs"]+1):
            start = time.monotonic()
            model.train()
            generator = torch.Generator().manual_seed(seed + epoch)
            sampler = None
            if settings["lds_sampling"]:
                sampler = WeightedRandomSampler(torch.as_tensor(lds_weights(train.age_years), dtype=torch.double),
                                                num_samples=len(train), replacement=True, generator=generator)
            loader = DataLoader(train_ds, batch_size=settings["batch_size"], shuffle=sampler is None,
                                sampler=sampler, num_workers=settings["num_workers"], pin_memory=device.type=="cuda",
                                worker_init_fn=seed_worker, generator=generator)
            total_loss, seen, optimizer_steps, skipped_steps = 0.0, 0, 0, 0
            for batch_index, batch in enumerate(loader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                optimizer.zero_grad(set_to_none=True)
                x, y = batch["image"].to(device), batch["age"].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    prediction = model(x).reshape(-1)
                    loss = criterion(prediction, y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad_norm"])
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    skipped_steps += 1
                else:
                    optimizer_steps += 1
                total_loss += float(loss.detach()) * len(y)
                seen += len(y)
            if optimizer_steps == 0:
                raise RuntimeError("No optimizer update completed; inspect AMP overflows before accepting this run")
            scheduler.step()
            predictions = predict(model, val_loader, device, amp, max_batches)
            validation = val.merge(predictions, on="sample_id", how="inner", validate="one_to_one")
            if not smoke and len(validation) != len(val):
                raise ValueError("Incomplete validation predictions")
            metrics = regression_metrics(validation.age_years, validation.prediction)
            selection = settings["selection"]
            if selection not in {"mae", "composite"}:
                raise ValueError(f"Unknown selection criterion: {selection}")
            score = metrics["mae"] if selection == "mae" else 0.5*(metrics["mae"]+metrics["macro_mae"])
            improved = score < best_score - 1e-4
            if improved:
                best_score = score
                best_epoch = epoch
            bad_epochs = 0 if improved else bad_epochs+1
            row = {"epoch":epoch, "train_loss":total_loss/seen, "val_mae":metrics["mae"],
                   "optimizer_steps":optimizer_steps, "amp_skipped_steps":skipped_steps,
                   "val_rmse":metrics["rmse"], "val_macro_mae":metrics["macro_mae"], "val_selection":score,
                   "learning_rate":optimizer.param_groups[0]["lr"], "seconds":time.monotonic()-start}
            history.append(row)
            pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
            state = {"model":model.state_dict(), "optimizer":optimizer.state_dict(),
                     "scheduler":scheduler.state_dict(), "scaler":scaler.state_dict(),
                     "epoch":epoch, "best_score":best_score, "bad_epochs":bad_epochs,
                     "config":config, "provenance":provenance,
                     "rng_python":random.getstate(), "rng_numpy":np.random.get_state(),
                     "rng_torch":torch.get_rng_state(),
                     "rng_cuda":torch.cuda.get_rng_state_all() if device.type=="cuda" else None}
            atomic_save(directory/"last.pt", state)
            if improved:
                atomic_save(directory/"best.pt", state)
                validation[["sample_id","source","age_years","age_bin","cv_fold","prediction"]].to_csv(directory/"validation_predictions.csv",index=False)
                write_json(directory/"best-metrics.json",metrics)
                if config["tracking"].get("upload_checkpoints", True):
                    log_files(run, f"server-checkpoint-{run_id}", "checkpoint", [directory/"best.pt"],
                              metadata={"epoch":epoch, "validation_score":score, "scope":config["scope"]})
            run.log(row, step=epoch)
            print(json.dumps(row), flush=True)
            if bad_epochs >= settings["patience"]:
                break
        best_metrics = json.loads((directory/"best-metrics.json").read_text())
        best_predictions = pd.read_csv(directory/"validation_predictions.csv")
        write_json(directory/"subgroup-metrics.json", subgroup_metrics(best_predictions))
        run.summary.update({f"best_val/{k}":v for k,v in best_metrics.items() if v is not None})
        run.summary.update({"best_epoch":best_epoch, "completed_epochs":len(history)})
        artifact_paths = [directory/p for p in ["config.json","provenance.json","history.csv","best-metrics.json","subgroup-metrics.json","dummy-validation.json"]]
        if config["tracking"].get("upload_predictions",True):
            artifact_paths.append(directory/"validation_predictions.csv")
        if config["tracking"].get("upload_checkpoints",True):
            artifact_paths.extend([directory/"best.pt",directory/"last.pt"])
        checksums = {p.name:file_hash(p) for p in artifact_paths}
        write_json(directory/"checksums.json", checksums)
        artifact_paths.append(directory/"checksums.json")
        artifact = log_files(run, f"server-{config['name']}-f{fold}-{run_id}", "smoke" if smoke else "model", artifact_paths,
                             metadata={"scope":config["scope"], "manifest_sha256":provenance["manifest_sha256"]})
        if config["tracking"]["mode"] == "online":
            artifact.wait()
            artifact_ref = artifact.qualified_name
        else:
            artifact_ref = None
        write_json(directory/"result.json", {"status":"complete", "scope":config["scope"],
                    "best_metrics":best_metrics, "epochs":len(history), "best_epoch":best_epoch, "artifact":artifact_ref,
                    "wandb_url":run.url, "holdout_evaluated":False})
        print(f"Completed: {directory}", flush=True)
    return directory
