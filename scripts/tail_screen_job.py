"""One immutable matched fold-0 tail continuation arm."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.tail_specialization import ARMS, resolved_config
from dental_age.tail_training import train_arm

parser = argparse.ArgumentParser()
parser.add_argument("--spec", default="configs/tail-screen.yaml")
parser.add_argument("--arm", choices=ARMS, required=True)
args = parser.parse_args()
if Path.cwd().resolve() != Path(__file__).resolve().parents[1]: raise SystemExit("Run from project root")
from dental_age.tail_specialization import verify_spec
spec, _ = verify_spec(args.spec)
train_arm(resolved_config(args.spec, args.arm), Path(spec["output"])/"jobs"/args.arm)
