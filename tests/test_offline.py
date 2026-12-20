import io
import json
import sys

import numpy as np
import pytest

from pandora import cli
from pandora.actions import ActionSpace
from pandora.config import Config, SimulationConfig
from pandora.data import Episode
from pandora.integration import load_controller
from pandora.offline import train_from_directory
from pandora.simulator import observation_dim


@pytest.fixture
def records(tmp_path):
    config = Config(
        simulation=SimulationConfig(sites=1, users=3, slots=6, train_episodes=2),
        seeds=[0],
    )
    config.learning.epochs = 1
    config.learning.fl_period = 6
    space = ActionSpace(3, 2)
    actions = np.tile(space.neutral(), (6, 1))
    obs = np.zeros((6, observation_dim(space)))
    obs[:, 12:21] = np.eye(3).ravel()
    obs[:, -space.dim :] = actions
    local = tmp_path / "input" / "site-0"
    for num, split in [(10, "train"), (2, "train"), (11, "calibration")]:
        obs[:, 0] = num
        e = Episode(num, split, obs, actions, actions, actions, np.zeros((6, 5)))
        e.save(local / f"{split}-{num}.npz")
    # Offline training must not try to open test files.
    (local / "test-12.npz").write_bytes(b"test data")
    return config, local, tmp_path / "output"


def test_offline_training_prefix_and_versioned_checkpoint(records):
    config, local, output = records
    train_from_directory(config, local.parent, output, seed=3)
    site = output / "site-0"
    controller = load_controller(site / "pandora.pt", site / "calibration.npz", [0, 1, 2])
    synth = controller.synthesizer
    # The final prefix includes both completed episodes, excluding calibration.
    assert float(synth.model.feature_mean[0]) == pytest.approx(6)
    assert synth.seed == 3017
    meta = json.loads((site / "calibration.json").read_text())
    assert meta["model_id"] == synth.calibrator.model_id
    assert meta["calibration_id"] == synth.calibrator.calibration_id
    with pytest.raises(ValueError, match="empty"):
        train_from_directory(config, local.parent, output, seed=3)


@pytest.mark.parametrize("fault", ["prefix", "observation", "slice", "proposal", "executed", "KPI"])
def test_reject_bad_training_records_before_writing(records, fault):
    config, local, output = records
    path = local / "train-10.npz"
    e = Episode.load(path)
    if fault == "prefix":
        e.split = "test"
    elif fault == "observation":
        e.observations = e.observations[:, :-1]
    elif fault == "slice":
        e.observations[:, 12:15] = [0, 1, 0]
    elif fault == "proposal":
        e.proposals[0, 3:5] = 0
    elif fault == "executed":
        e.executed[0, 0] = 1.1
    else:
        e.kpis[0, 3] = 1.1
    e.save(path)
    with pytest.raises(ValueError, match=fault):
        train_from_directory(config, local.parent, output, seed=3)
    assert not output.exists()


def test_cli_control_replies_do_not_reuse_stale_request_versions(monkeypatch, capsys, tmp_path):
    # Invalid requests leave the protocol state untouched.
    session = cli.JsonlSession(None, tmp_path / "audit.jsonl")
    stream = '{"version":1}\n{malformed\n[]\n{"version":99}\n{"version":2}\n'
    monkeypatch.setattr(sys, "stdin", io.StringIO(stream))
    with pytest.raises(ValueError, match="finish"):
        cli._control(session)
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all("error" in reply for reply in replies)
    assert [reply["version"] for reply in replies] == [1, 2, 2, 2, 2]
    assert session.slot == 0


def test_control_stops_after_accepted_final_feedback(records, monkeypatch, capsys):
    config, local, output = records
    train_from_directory(config, local.parent, output, seed=1)
    site = output / "site-0"
    calibration = site / "calibration.npz"
    reference = Episode.load(calibration)
    neutral = ActionSpace(3, 2).neutral().tolist()
    messages = [
        dict(type="step", observation=reference.observations[0].tolist(), proposal=neutral),
        dict(type="readback", attempt=0, executed=None),
        dict(type="readback", attempt=1, executed=neutral),
        dict(type="finish", slot=1, feedback=dict(slot=0, kpis=[2, 2, 0, 0, 1])),
    ]
    stream = "".join(json.dumps({"version": 2, "slot": 0, **m}) + "\n" for m in messages)
    monkeypatch.setattr(sys, "stdin", io.StringIO(stream + "trailing line\n"))
    audit = output / "audit.jsonl"
    cli.main(
        [
            "control",
            "--checkpoint",
            str(site / "pandora.pt"),
            "--calibration",
            str(calibration),
            "--slices",
            "0,1,2",
            "--audit",
            str(audit),
        ]
    )
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(replies) == 4 and replies[-1]["finished"]
    assert not replies[1]["accepted"] and replies[2]["accepted"]
    assert json.loads(audit.read_text())["neutral_retry"]


def test_cli_sweep_presets_and_overrides(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "load_config", lambda _: Config())
    monkeypatch.setattr(cli, "run_experiment", lambda *args: calls.append(args))
    monkeypatch.setattr(cli, "plot_run", lambda path: path)
    for parameter, (section, expected) in cli._SWEEPS.items():
        calls.clear()
        cli.main(
            [
                "sweep",
                "--output",
                str(tmp_path),
                "--parameter",
                parameter,
                "--seeds",
                "4",
                "5",
                "--repetitions",
                "2",
            ]
        )
        values = [getattr(getattr(c, section), parameter) for c, _, _ in calls]
        if parameter == "weights":
            assert all(isinstance(row, list) and sorted(row) == [1, 1.5, 2] for row in values)
            values = [tuple(row) for row in values]
            assert len(set(values)) == 6
            assert calls[0][1] == tmp_path / "weights-1-1.5-2"
        assert tuple(values) == expected
        assert all(c.seeds == [4, 5] and c.repetitions == 2 for c, _, _ in calls)
        assert len({p for _, p, _ in calls}) == len(expected)
        if parameter == "correction_budget":
            assert calls[0][2] == ["risk-targeted", "random-selection"]
        if parameter == "aggressiveness":
            assert calls[1][1] == tmp_path / "gamma-1"


def test_custom_weights_are_grouped_into_triples(tmp_path):
    runs = cli._sweep_runs(Config(), tmp_path, "weights", [1, 1, 1, 1.5, 2, 1])
    assert [c.envelope.weights for c, _ in runs] == [[1, 1, 1], [1.5, 2, 1]]


@pytest.mark.parametrize(
    "flags",
    [
        ["--parameter", "period", "--values", "1", "2.5"],
        ["--parameter", "candidates", "--values", "128", "9"],
        ["--parameter", "weights", "--values", "1", "2"],
        ["--parameter", "weights", "--values", "1", "2", "0"],
        ["--values", "1", "1.0"],
        ["--values", "nan"],
        ["--repetitions", "0"],
        ["--seeds", "2", "2"],
    ],
)
def test_invalid_grid_never_starts_a_partial_run(monkeypatch, tmp_path, flags):
    monkeypatch.setattr(cli, "load_config", lambda _: Config())
    monkeypatch.setattr(cli, "run_experiment", lambda *_: pytest.fail("Unexpected run"))
    with pytest.raises(SystemExit) as error:
        cli.main(["sweep", "--output", str(tmp_path), *flags])
    assert error.value.code == 2
