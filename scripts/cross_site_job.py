"""One registered source-only direction."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.cross_site import DIRECTIONS, resolved_config, verify_spec
from dental_age.cross_site_training import train_direction

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/cross-site-screen.yaml")
    parser.add_argument("--direction", required=True, choices=list(DIRECTIONS))
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]: raise SystemExit("Run from project root")
    spec, _ = verify_spec(args.spec)
    train_direction(resolved_config(args.spec, args.direction), Path(spec["output"])/"jobs"/args.direction)
