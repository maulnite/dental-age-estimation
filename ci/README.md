# Optional GitHub Actions workflow

`research-checks.github-actions.yml` runs CPU-only leakage, metric, and archive
checks. It is a ready-to-activate template, not an active workflow.

The connected `gh-orie` OAuth token rejected pushes containing workflow files
because it lacks the `workflow` scope. No token permissions were changed.
When the repository owner enables the necessary permission, copy the template
to `.github/workflows/checks.yml` and push that commit. Local validation works
without this permission: `.venv/bin/python -m pytest -q`.
