"""Exercise a frozen site checkpoint and the pause/apply/read-back boundary."""

import json

import numpy as np
import pytest
import torch

from pandora.actions import ActionSpace
from pandora.config import Config
from pandora.data import Episode
from pandora.integration import JsonlSession, load_controller, save_checkpoint
from pandora.learning import ImpactModel
from pandora.simulator import observation_dim


@pytest.fixture
def site(tmp_path):
    config = Config()
    config.envelope.deadline_ms = 3000  # Protocol tests do not benchmark the CPU.
    space = ActionSpace(20, 2)
    assert (observation_dim(space), space.dim) == (265, 63)
    slices = np.arange(space.users) % 3
    observations = np.zeros((4, 265))
    observations[:, 0] = 1.5
    observations[:, 80:140] = np.eye(3)[slices].ravel()
    actions = np.tile(space.neutral(), (4, 1))
    actions[2:, 0] = 0.4
    observations[:, -63:] = space.neutral()
    calibration = tmp_path / "calibration.npz"
    Episode(4, "calibration", observations, actions, actions, actions, np.zeros((4, 5))).save(
        calibration
    )
    # Both actions have support at this context. Keep risk below the gate.
    model = ImpactModel(328)
    with torch.no_grad():
        model.observation_dim.fill_(265)
        model.feature_median[0] = 1.5
        model.risk_head.weight.zero_()
        model.risk_head.bias.fill_(-10)
    checkpoint = tmp_path / "go-hp.pt"
    save_checkpoint(checkpoint, model, config, 0, calibration, "go-hp", dispatch_seed=17)
    return checkpoint, calibration, slices


@pytest.fixture
def bridge(site, tmp_path):
    controller = load_controller(*site)
    assert controller.synthesizer.seed == 17
    session = JsonlSession(controller, tmp_path / "audit.jsonl")
    observation = Episode.load(site[1]).observations[0].tolist()
    observation[0] = None
    step = {
        "version": 2,
        "slot": 0,
        "type": "step",
        "observation": observation,
        "proposal": controller.synthesizer.space.neutral().tolist(),
    }
    return session, step


def readback(applied, attempt=0):
    return {"version": 2, "type": "readback", "slot": 0, "attempt": attempt, "executed": applied}


def finish():
    return {
        "version": 2,
        "type": "finish",
        "slot": 1,
        "feedback": {"slot": 0, "kpis": [12, 10, 0, 0, 1]},
    }


def test_changed_supported_delivery_is_the_only_execution_in_audit(bridge):
    session, step = bridge
    reply = session.handle(step)
    assert session.handle(step) == reply and reply["attempt"] == 0
    with pytest.raises(ValueError, match="Read-back"):
        session.handle(finish())
    changed = reply["action"].copy()
    changed[0] = 0.4
    ack = session.handle(readback(changed))
    assert ack["accepted"] and session.handle(readback(changed)) == ack
    assert not session.audit_path.exists()
    wrong_echo = finish()
    wrong_echo["feedback"]["executed"] = reply["action"]
    with pytest.raises(ValueError, match="differs"):
        session.handle(wrong_echo)
    assert session.handle(finish())["finished"] and session.handle(finish())["finished"]
    record = json.loads(session.audit_path.read_text())
    assert record["executed"] == changed and record["projected"] == reply["action"]
    assert record["observation"][0] == 1.5 and not record["neutral_retry"]
    assert record["model_id"] and record["calibration_id"]


def test_feedback_is_committed_once_per_valid_step(bridge):
    session, step = bridge
    first = session.handle(step)
    assert session.handle(readback(first["action"]))["accepted"]
    next_step = {**step, "slot": 1, "feedback": finish()["feedback"]}
    with pytest.raises(ValueError, match="63"):
        session.handle({**next_step, "proposal": []})
    assert not session.audit_path.exists()
    second = session.handle(next_step)
    assert session.handle(next_step) == second
    assert session.handle({**readback(second["action"]), "slot": 1})["accepted"]
    last = finish()
    last["slot"], last["feedback"]["slot"] = 2, 1
    assert session.handle(last)["finished"]
    records = [json.loads(row) for row in session.audit_path.read_text().splitlines()]
    assert [row["slot"] for row in records] == [0, 1]


@pytest.mark.parametrize("failure", ["delivery", "domain", "unsupported"])
def test_rejected_delivery_requires_verified_neutral_before_closing_slot(bridge, failure):
    session, step = bridge
    reply = session.handle(step)
    changed = reply["action"].copy()
    if failure == "domain":
        changed[-3:] = [1, 1, 1]
    elif failure == "unsupported":
        changed[0] = 0.1
    else:
        changed = None
    retry = session.handle(readback(changed))
    assert retry == session.handle(readback(changed)) and not retry["accepted"]
    assert retry["attempt"] == 1 and retry["action"] == [0.5] * 63
    with pytest.raises(ValueError, match="current attempt"):
        session.handle(readback(retry["action"]))
    with pytest.raises(ValueError, match="Neutral delivery"):
        session.handle(readback(None, 1))
    with pytest.raises(ValueError, match="Read-back"):
        session.handle(finish())
    assert session.handle(readback(retry["action"], 1))["accepted"]
    assert session.handle(finish())["finished"]
    record = json.loads(session.audit_path.read_text())
    assert record["neutral_retry"] and record["executed"] == retry["action"]
    assert record["reason"] == "delivery-failure"


def test_failed_readback_preserves_original_output_rejection(site, tmp_path):
    checkpoint, calibration, _ = site
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved["state_dict"]["risk_head.bias"].fill_(10)
    torch.save(saved, checkpoint)
    controller = load_controller(*site)
    episode = Episode.load(calibration)
    session = JsonlSession(controller, tmp_path / "audit.jsonl")
    step = {
        "version": 2,
        "slot": 0,
        "type": "step",
        "observation": episode.observations[0].tolist(),
        "proposal": episode.proposals[0].tolist(),
    }
    assert session.handle(step)["reason"] == "output-risk"
    # This changed action lies in support but exceeds the same risk gate.
    retry = session.handle(readback(episode.executed[-1].tolist()))
    assert not retry["accepted"]
    ack = session.handle(readback(retry["action"], 1))
    assert ack["accepted"] and ack["reason"] == "output-risk"
    assert session.handle(finish())["finished"]
    assert json.loads(session.audit_path.read_text())["reason"] == "output-risk"


def test_reject_malformed_requests_but_allow_proposals_over_joint_caps(bridge):
    session, step = bridge
    with pytest.raises(ValueError, match="265"):
        session.handle({**step, "observation": [0] * 264})
    with pytest.raises(ValueError, match="63"):
        session.handle({**step, "proposal": [0.5] * 80})
    with pytest.raises(ValueError, match="steering"):
        session.handle({**step, "proposal": [0] * 63})
    step["proposal"][-3:] = [1, 1, 1]
    reply = session.handle(step)
    assert session.controller.synthesizer.space.valid(np.asarray(reply["action"]))
    with pytest.raises(ValueError, match="version"):
        session.handle({**finish(), "version": 1})
    assert session.handle(readback(reply["action"]))["accepted"]
    assert session.handle(finish())["finished"]


def test_checkpoint_rejects_mismatched_site_version_or_calibration(site):
    checkpoint, calibration, slices = site
    with pytest.raises(ValueError, match="slice ID"):
        load_controller(checkpoint, calibration, slices[:-1])
    with pytest.raises(ValueError, match="UE order"):
        load_controller(checkpoint, calibration, np.roll(slices, 1))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key, value, error in [
        ("format_version", 1, "version"),
        ("input_dim", 345, "dimension"),
    ]:
        torch.save({**saved, key: value}, checkpoint)
        with pytest.raises(ValueError, match=error):
            load_controller(*site)
    torch.save(saved, checkpoint)
    calibration.write_bytes(b"different calibration data")
    with pytest.raises(ValueError, match="does not match"):
        load_controller(*site)
