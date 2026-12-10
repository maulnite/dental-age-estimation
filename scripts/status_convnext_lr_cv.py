"""Inspect the five-fold LR study using only local durable status files."""
import sys
from status_backbone_study import main

if __name__ == "__main__":
    if "--directory" not in sys.argv:
        sys.argv.extend(["--directory", "runs/convnext-lr-fivefold-v1"])
    main()
