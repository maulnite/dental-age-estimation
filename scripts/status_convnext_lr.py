"""Inspect the LR queue using its durable files only."""
import sys
from status_backbone_study import main

if __name__ == "__main__":
    if "--directory" not in sys.argv:
        sys.argv.extend(["--directory", "runs/convnext-lr-followup-v1"])
    main()
