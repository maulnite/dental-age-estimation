"""One new 08E fold; fold 0 can only be reused, never retrained here."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.provenance import git_state
from dental_age.representation_cv import VARIANTS, cv_config
from dental_age.representation_cv_training import train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/representation-cv.yaml")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Run committed 08E sources from the project root")
    if not Path(args.output).resolve().is_relative_to(Path.cwd().resolve()/"runs"):
        raise SystemExit("Output must stay inside project runs/")
    train_model(cv_config(args.spec, args.variant, args.fold), args.output)


if __name__ == "__main__":
    main()
