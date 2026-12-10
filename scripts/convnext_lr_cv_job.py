"""Run exactly one new fold using the unchanged, pretrained low-LR trainer."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.convnext_lr_cv import cv_config
from dental_age.convnext_lr_training import train_model
from dental_age.provenance import git_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/convnext-lr-cv.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Run committed scientific sources at project root")
    if not Path(args.output).resolve().is_relative_to(Path.cwd().resolve() / "runs"):
        raise SystemExit("Output must stay inside project runs/")
    train_model(cv_config(args.spec, args.model, args.fold), args.output)


if __name__ == "__main__":
    main()
