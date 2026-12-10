"""Bounded optimizer parity and real batch-16 CUDA checks, never model selection."""
import argparse
import copy
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch import nn

from dental_age.backbones import StandardizedHead, StandardizedHuber, build_backbone
from dental_age.convnext_lr import followup_config, grouped_optimizer, optimizer_specification, verify_followup
from dental_age.data import load_development
from dental_age.pixel_cache import PixelCache
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run
from dental_age.training import DentalDataset, seed_everything, transforms


def equal_group_parity(model, x, y, settings, criterion, steps):
    """One group vs two at equal LRs, identical RNG, moments, scheduler, and weights."""
    other = copy.deepcopy(model)
    before = torch.get_rng_state().clone()
    first = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    second = grouped_optimizer(other, {**settings, "backbone_learning_rate": settings["learning_rate"]})
    if not torch.equal(before, torch.get_rng_state()):
        raise AssertionError("Optimizer grouping consumed model/augmentation RNG")
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-6) for opt in (first, second)]
    scalers = [torch.cuda.amp.GradScaler(enabled=x.is_cuda) for _ in range(2)]
    updates, skips = [0, 0], [0, 0]
    model.train()
    other.train()
    for _ in range(steps):
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if x.is_cuda else None
        for index, (network, opt, scaler, scheduler) in enumerate(zip((model, other), (first, second), scalers, schedulers)):
            torch.set_rng_state(rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16) if x.is_cuda else nullcontext():
                loss = criterion(network(x).reshape(-1), y)
            if not torch.isfinite(loss):
                raise AssertionError("Nonfinite parity loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(network.parameters(), settings["clip_grad_norm"])
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = scaler.get_scale() < scale
            skips[index] += int(skipped)
            updates[index] += int(not skipped)
            scheduler.step()
        if updates[0] != updates[1] or skips[0] != skips[1]:
            raise AssertionError("Optimizer grouping changed AMP update decisions")
        for name in model.state_dict():
            if not torch.equal(model.state_dict()[name], other.state_dict()[name]):
                raise AssertionError(f"Equal-LR parameter/buffer mismatch: {name}")
        for a, b in zip(model.parameters(), other.parameters()):
            for key, value in first.state[a].items():
                actual = second.state[b][key]
                if isinstance(value, torch.Tensor):
                    if not torch.equal(value, actual):
                        raise AssertionError(f"Optimizer state mismatch: {key}")
                elif value != actual:
                    raise AssertionError(f"Optimizer state mismatch: {key}")
        if schedulers[1].get_last_lr() != schedulers[0].get_last_lr() * 2:
            raise AssertionError("Equal-LR two-group schedule changed")
    return {"bitwise_states_and_moments_equal": True, "grouping_preserves_rng": True,
            "attempts": steps, "updates_per_arm": updates[0], "amp_skips_per_arm": skips[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/convnext-lr-followup.yaml")
    parser.add_argument("--output", default="runs/convnext-lr-preflight-v1")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Preflight requires committed sources at project root")
    spec, study = verify_followup(args.spec, require_preflight=False)
    directory = Path(args.output)
    if not directory.resolve().is_relative_to(Path.cwd().resolve() / "runs"):
        raise SystemExit("Preflight output must stay in project runs/")
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.20)
    if torch.cuda.mem_get_info()[0] < 8 * 1024 ** 3:
        raise SystemExit("Insufficient free GPU memory for bounded parity check")
    config = followup_config(args.spec, spec["models"][0], require_preflight=False)
    config["scope"] = "technical-optimizer-preflight-no-ranking"
    write_json(directory / "config.json", config)
    write_json(directory / "provenance.json", {"created_at": utc_now(), "git": git_state(), "environment": environment()})
    frame, root, _ = load_development(config["data"]["prepared_dir"])
    train = frame.loc[frame.cv_fold != 0]
    cache = PixelCache(study["pixel_cache"], frame, config["image"])
    standardization = {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}
    report = {"source_sha256": spec["source_sha256"], "study_sha256": spec["study_sha256"],
              "environment": environment(), "seed": spec["seed"], "models": {},
              "cpu_equal_lr_full_cosine": None, "all_passed": False,
              "input_n": 16, "input_membership_sha256": hashlib.sha256("\n".join(train.sample_id.iloc[:16]).encode()).hexdigest()}
    seed_everything(spec["seed"], True)
    tiny = StandardizedHead(nn.Sequential(nn.Linear(3, 5), nn.GELU()), 5, mean=28., std=12.)
    report["cpu_equal_lr_full_cosine"] = equal_group_parity(tiny, torch.randn(8, 3), torch.arange(8.) + 20,
                                                          config["training"], StandardizedHuber(12.), 20)
    run_id = uuid.uuid4().hex[:8]
    with start_run(config, directory, "technical-preflight", "convnext-lr-preflight-v1", run_id) as run:
        write_json(directory / "wandb-run.json", {"id": run.id, "url": run.url})
        for model_id in spec["models"]:
            seed_everything(spec["seed"], True)
            model = build_backbone(model_id, study["weights"], age_standardization=standardization).cuda()
            dataset = DentalDataset(train, root, transforms(config["image"], True), cache=cache)
            samples = [dataset[i] for i in range(16)]
            x = torch.stack([sample["image"] for sample in samples]).cuda()
            y = torch.stack([sample["age"] for sample in samples]).cuda()
            criterion = StandardizedHuber(standardization["std"])
            parity = equal_group_parity(model, x, y, config["training"], criterion, 6)
            if parity["updates_per_arm"] < 2:
                raise AssertionError("Insufficient real equal-LR GPU parity updates")
            del model
            gc.collect()
            torch.cuda.empty_cache()
            seed_everything(spec["seed"], True)
            model = build_backbone(model_id, study["weights"], age_standardization=standardization).cuda()
            optimizer = grouped_optimizer(model, config["training"])
            groups = optimizer_specification(model, optimizer)
            initial = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
            scaler = torch.cuda.amp.GradScaler(init_scale=65536.)
            updates = attempts = 0
            model.train()
            while updates < 2 and attempts < 16:
                attempts += 1
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = criterion(model(x), y)
                if not torch.isfinite(loss):
                    raise AssertionError("Nonfinite lower-LR loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updates += int(scaler.get_scale() >= scale)
            if updates != 2:
                raise AssertionError("Lower-LR preflight completed fewer than two updates")
            changed = {group: any(not torch.equal(initial[name], parameter.detach().cpu())
                                 for name, parameter in model.named_parameters() if name.startswith(group + "."))
                       for group in ("backbone", "head")}
            if not all(changed.values()) or not all(torch.isfinite(p).all() for p in model.parameters()):
                raise AssertionError("Nonfinite weights or missing head/backbone updates")
            model.eval()
            with torch.no_grad():
                expected = model(x[:2]).detach().clone()
            temporary = directory / "technical-checkpoint.pt"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, temporary)
            state = torch.load(temporary, map_location="cuda")
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            with torch.no_grad():
                if not torch.equal(expected, model(x[:2])):
                    raise AssertionError("Checkpoint restore prediction mismatch")
            temporary.unlink()  # Only this preflight's temporary checkpoint; no canary model published.
            report["models"][model_id] = {"equal_lr_parity": parity, "lower_lr_updates": updates,
                    "lower_lr_attempts": attempts, "both_groups_changed": changed, "checkpoint_restore_bitwise_equal": True,
                    "optimizer_groups": groups, "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
            del model, optimizer, state, initial, x, y, samples
            gc.collect()
            torch.cuda.empty_cache()
            print(json.dumps({"model": model_id, "parity": parity, "lower_lr_updates": updates}), flush=True)
        report["all_passed"] = True
        write_json(directory / "report.json", report)
        paths = [directory / name for name in ("config.json", "provenance.json", "report.json")]
        write_json(directory / "checksums.json", {p.name: file_hash(p) for p in paths})
        artifact = log_files(run, "convnext-lr-preflight-v1", "smoke", paths + [directory / "checksums.json"],
                             metadata={"scope": config["scope"]})
        artifact.wait()
        result = {"status": "complete", "run_id": run.id, "wandb_url": run.url, "scope": config["scope"],
                  "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
