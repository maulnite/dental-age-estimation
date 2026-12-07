# Notebook provenance

`archive/` preserves the code and Markdown from the 21 supplied Kaggle
notebooks. Outputs, embedded figures, attachments, execution state, and session
metadata are removed. These are historical references and retain Kaggle paths;
they are **not** the server execution interface.

The original notebooks stay unchanged in the ignored `reference-notebook/`
folder. `manifest.json` records original and sanitized SHA-256 hashes.

Regenerate with `python scripts/archive_notebooks.py` when the original source
files are intentionally updated. Run the server pipeline through the package
CLI documented in the root README.

