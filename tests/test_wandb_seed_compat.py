import random

from dental_age.tracking import isolate_artifact_ids


def test_seeded_runs_have_independent_artifact_ids_without_consuming_training_rng():
    import wandb
    assert wandb.__version__ == "0.23.1"
    isolate_artifact_ids()
    from wandb.sdk.artifacts import artifact
    random.seed(20260903)
    before = random.getstate()
    first = artifact.generate_fast_id(128)
    assert random.getstate() == before
    random.seed(20260903)
    second = artifact.generate_fast_id(128)
    assert first != second
    assert len(first) == len(second) == 128
    assert set(first + second) <= set("abcdefghijklmnopqrstuvwxyz0123456789")


def test_reapplying_compatibility_does_not_reset_the_private_generator():
    isolate_artifact_ids()
    from wandb.sdk.lib import runid
    generator = runid.generate_fast_id
    isolate_artifact_ids()
    assert runid.generate_fast_id is generator
