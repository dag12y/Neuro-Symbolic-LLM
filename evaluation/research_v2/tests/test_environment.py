"""Exercise statistics locally and simulate hardware without downloads or GPU use."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from common import read
from research_v2 import environment


@pytest.mark.parametrize("broken", [False, True])
def test_stats_dependency_isolation(monkeypatch, broken):
    run = Mock(return_value=SimpleNamespace(returncode=int(broken)))
    monkeypatch.setattr(environment.subprocess, "run", run)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    versions = environment.statistics()
    assert versions["numpy"] and versions["scipy"]
    assert versions["isolated_fallback"] is broken
    assert run.call_count == 1 + int(broken)
    if broken:
        command = run.call_args.args[0]
        assert (
            "--target" in command
            and "scipy==1.18.1" in command
            and "numpy==2.5.5" in command
        )


def test_dual_device_identity(monkeypatch):
    gpu = "0, Tesla T4, GPU-A, 15360, 14912, 580"
    other = gpu.replace("0, Tesla", "1, Tesla")
    capture = Mock(
        side_effect=[
            gpu,
            gpu + "\n" + other,
            gpu + "\n" + other.replace("GPU-A", "GPU-B"),
        ]
    )
    monkeypatch.setattr(environment.launch, "capture", capture)
    for _ in range(2):
        with pytest.raises(ValueError, match="two distinct"):
            environment.devices()
    assert [r[2] for r in environment.devices()] == ["GPU-A", "GPU-B"]


@pytest.mark.parametrize("swapped", [True, False])
def test_worker_placement_and_diagnostic_checkpoint(monkeypatch, tmp_path, swapped):
    def memory(left, right):
        return [[None] * 4 + [free] for free in [left, right]]

    readings = Mock(
        side_effect=[
            memory(14912, 14912),
            memory(14912, 5400) if swapped else memory(5400, 14912),
            memory(5400, 5400),
        ]
    )
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(environment, "devices", readings)
    for name in ["resources", "downloads", "statistics", "check_parsers"]:
        monkeypatch.setattr(environment, name, lambda: {})
    monkeypatch.setattr(environment.launch, "install", lambda: {})

    def load(i, servers):
        assert i == len(servers)
        servers.append(SimpleNamespace(poll=lambda: None))
        return {"size_vram": 9500 * 2**20}

    monkeypatch.setattr(environment.launch, "load", load)
    servers: list = []
    if swapped:
        with pytest.raises(ValueError, match="assigned GPU"):
            environment.prepare(tmp_path, servers)
        assert "worker 0" in read(tmp_path / "environment.json")["phase"]
    else:
        environment.prepare(tmp_path, servers)
        assert (
            len(servers) == 2
            and read(tmp_path / "environment.json")["phase"] == "ready"
        )
