"""One authorized new fold-0 representation training job."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dental_age.provenance import git_state
from dental_age.representation_study import variant_config
from dental_age.representation_training import train_model


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',default='configs/representation-screen.yaml')
    parser.add_argument('--variant',choices=['letterbox_256','letterbox_320','dualview_320'],required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if Path.cwd().resolve()!=Path(__file__).resolve().parents[1] or git_state()['dirty']:
        raise SystemExit('Training requires committed sources at project root')
    if not Path(args.output).resolve().is_relative_to(Path.cwd().resolve()/'runs'):
        raise SystemExit('Output must stay inside project runs/')
    train_model(variant_config(args.spec,args.variant),args.output)


if __name__=='__main__':main()
