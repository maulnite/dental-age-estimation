"""Execute exactly one frozen study job in an isolated child process."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.backbone_study import resolved_config, verify_study
from dental_age.provenance import git_state, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", default="configs/backbone-study.yaml")
    parser.add_argument("--kind", choices=["probe", "native", "diagnostic"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study, _ = verify_study(args.study)
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Run a committed study from the repository root")
    output = Path(args.output).resolve()
    if not output.is_relative_to(Path.cwd().resolve() / "runs"):
        raise SystemExit("Job outputs must remain in project runs/")
    if args.kind == "probe":
        if args.smoke or args.fold != 0:
            raise SystemExit("Probes use the frozen fold-0 partition")
        from dental_age.backbone_probes import run_probe
        run_probe(args.study, args.model, args.output)
    else:
        from dental_age.backbone_training import train_model
        config = resolved_config(args.study, args.model, args.kind, args.fold)
        train_model(config, args.output, smoke=args.smoke)


if __name__ == "__main__":
    main()
