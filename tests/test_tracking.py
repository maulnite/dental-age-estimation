import os
import sys
from types import SimpleNamespace

import pytest

from dental_age.tracking import start_run


def fake_wandb(monkeypatch):
    calls = []
    module = SimpleNamespace(
        init=lambda **kwargs: calls.append(kwargs) or SimpleNamespace(id="test"),
        Settings=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "wandb", module)
    return calls


def test_online_tracking_does_not_reuse_shared_netrc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    (tmp_path/".netrc").write_text("machine api.wandb.ai login shared password dummy-shared-key\n")
    monkeypatch.setenv("NETRC",str(tmp_path/".netrc"))
    calls = fake_wandb(monkeypatch)
    with pytest.raises(RuntimeError,match="project credential missing"):
        start_run({"tracking":{"mode":"online"}}, "run", "test", "test")
    assert calls == []


def test_project_key_is_passed_through_environment_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    (tmp_path/".secrets").mkdir()
    (tmp_path/".secrets/wandb-api-key").write_text("dummy-project-key\n")
    calls = fake_wandb(monkeypatch)
    config = {"tracking":{"mode":"online"}}
    start_run(config,"run","test","test")
    assert os.environ["WANDB_API_KEY"] == "dummy-project-key"
    assert "dummy-project-key" not in str(calls)
    assert not (tmp_path/".netrc").exists()


def test_offline_tracking_does_not_load_project_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY",raising=False)
    calls = fake_wandb(monkeypatch)
    start_run({"tracking":{"mode":"offline"}},"run","test","test")
    assert "WANDB_API_KEY" not in os.environ
    assert calls[0]["mode"] == "offline"
