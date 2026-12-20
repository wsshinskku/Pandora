"""Site-local checkpoint and JSONL bridge for the current-context dispatch loop."""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .actions import ActionSpace
from .calibration import RiskCalibrator
from .config import Config, EnvelopeConfig, LearningConfig, SimulationConfig
from .contracts import fallback_envelope
from .controller import Decision, PandoraController
from .data import Episode
from .learning import ImpactModel
from .simulator import observation_dim
from .synthesis import EnvelopeSynthesizer

_FORMAT = 2


def save_checkpoint(path, model, config, site, calibration_path, method="pandora", dispatch_seed=0):
    """Bind the frozen site model, training scales and exact calibration artifact."""
    torch.save(
        {
            "format_version": _FORMAT,
            "input_dim": int(model.input_dim),
            "state_dict": model.state_dict(),
            "config": config.to_dict(),
            "site": int(site),
            "method": method,
            "dispatch_seed": int(dispatch_seed),
            "calibration_sha256": hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),
        },
        path,
    )


def load_controller(checkpoint, calibration_path, slices, seed=None):
    """Restore one site. Older per-UE-priority checkpoints require retraining."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("format_version") != _FORMAT:
        raise ValueError(
            "Unsupported checkpoint version. Retrain for the operating-envelope schema."
        )
    raw = dict(saved["config"])
    config = Config(
        simulation=SimulationConfig(**raw.pop("simulation")),
        contract=EnvelopeConfig(**raw.pop("contract")),
        learning=LearningConfig(**raw.pop("learning")),
        **raw,
    ).validate()
    torch.set_num_threads(config.threads)
    space = ActionSpace(config.simulation.users, config.simulation.cells)
    if saved["input_dim"] != observation_dim(space) + space.dim:
        raise ValueError("Checkpoint input dimension does not match the observation/action schema")
    slices = np.asarray(slices)
    if (
        slices.shape != (space.users,)
        or not np.issubdtype(slices.dtype, np.integer)
        or np.any((slices < 0) | (slices > 2))
    ):
        raise ValueError("One slice ID (0, 1 or 2) is required for each UE")

    data = Path(calibration_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != saved["calibration_sha256"]:
        raise ValueError("Calibration file does not match this checkpoint")
    calibration = Episode.load(io.BytesIO(data))
    if (
        calibration.split != "calibration"
        or calibration.observations.shape[1] != observation_dim(space)
        or calibration.executed.shape[1] != space.dim
    ):
        raise ValueError("Invalid calibration split or dimensions")
    start = (2 + space.cells) * space.users
    one_hot = calibration.observations[:, start : start + space.slices * space.users]
    expected = np.eye(space.slices)[slices].ravel()
    if np.any(np.isfinite(one_hot) & (one_hot != expected)):
        raise ValueError("Slice IDs do not match the calibration site's UE order")

    model = ImpactModel(saved["input_dim"], config.learning.personalize)
    try:
        model.load_state_dict(saved["state_dict"])
    except RuntimeError as exc:
        raise ValueError("Incompatible predictor parameters") from exc
    if (
        any(not torch.isfinite(v).all() for v in model.state_dict().values())
        or torch.any(model.feature_scale <= 0)
        or torch.any(model.kpi_scale <= 0)
    ):
        raise ValueError("Invalid predictor weights or training scales")
    model.eval()
    calibrator = RiskCalibrator(config.contract, config.learning.calibrate).fit(
        model, calibration, space=space
    )
    return build_site_controller(
        config,
        model,
        calibrator,
        calibration,
        space,
        slices,
        saved["method"],
        saved["dispatch_seed"] if seed is None else seed,
    )


def build_site_controller(config, model, calibrator, calibration, space, slices, method, seed):
    """Use the same geometry and ablations in experiments and external sessions."""
    H, limits = space.coupling_template(slices)
    omit = {
        "pandora-no-cell": "cell",
        "pandora-no-slice": "slice",
        "pandora-no-slice-cell": "slice-cell",
    }.get(method)
    synthesis = EnvelopeSynthesizer(
        space,
        config.contract,
        model,
        calibrator,
        H,
        limits,
        fallback_envelope(space, H, limits),
        seed,
        coupling=config.learning.coupling,
        omit=omit,
    )
    return PandoraController(synthesis, method=method, calibration=calibration)


@dataclass
class _Pending:
    slot: int
    observation: np.ndarray
    proposal: np.ndarray
    decision: Decision
    retry: bool = False
    executed: np.ndarray | None = None


def _vector(values, size, field, *, nullable=False):
    if (
        not isinstance(values, list)
        or len(values) != size
        or any(type(v) not in (int, float) and not (nullable and v is None) for v in values)
    ):
        raise ValueError(f"Expected {size} numeric {field} entries")
    try:
        x = np.asarray(values, dtype=float)
    except OverflowError as error:
        raise ValueError(f"Nonfinite {field}") from error
    if np.any(abs(x) > np.finfo(np.float32).max) or (not nullable and np.isnan(x).any()):
        raise ValueError(f"Nonfinite {field}")
    return x


class JsonlSession:
    """One episode per process. v2 requires immediate read-back before advancing time."""

    def __init__(self, controller, audit_path):
        self.controller = controller
        self.audit_path = Path(audit_path)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        if self.audit_path.exists():
            raise ValueError("Use a new audit path for each session; resume is not implicit")
        self.slot, self.pending, self.finished = 0, None, False
        self.version = None
        self.last_request, self.last_response = None, None

    def _readback(self, request):
        p = self.pending
        if p is None or p.executed is not None or request["slot"] != p.slot:
            raise ValueError("No read-back pending for this slot")
        attempt = request.get("attempt")
        if type(attempt) is not int or attempt != int(p.retry) or "executed" not in request:
            raise ValueError("Read-back requires the current attempt and executed vector or null")
        s = self.controller.synthesizer
        applied = request["executed"]
        if applied is not None:
            applied = _vector(applied, s.space.dim, "executed")
        neutral = s.space.neutral()
        if p.retry:
            if applied is None or not np.array_equal(applied, neutral):
                raise ValueError("Neutral delivery not confirmed; keep simulation paused")
        elif not self.controller.readback_ok(p.observation, p.decision.projected, applied):
            p.retry = True
            return {
                "version": 2,
                "slot": p.slot,
                "accepted": False,
                "attempt": 1,
                "action": neutral.tolist(),
            }
        self.controller.acknowledge(p.decision, p.proposal, applied, retried=p.retry)
        p.executed = applied
        return {
            "version": 2,
            "slot": p.slot,
            "accepted": True,
            "path": p.decision.path,
            "reason": p.decision.reason,
        }

    def _feedback(self, feedback):
        p = self.pending
        if p is None:
            if feedback is not None:
                raise ValueError("Unexpected feedback before first control decision")
            return
        if self.version == 2 and p.executed is None:
            raise ValueError("Read-back required before advancing the slot")
        if (
            not isinstance(feedback, dict)
            or type(feedback.get("slot")) is not int
            or feedback["slot"] != p.slot
        ):
            raise ValueError("Feedback for the previous slot is required")
        kpis = _vector(feedback.get("kpis"), 5, "KPI")
        if np.any(kpis < 0) or np.any(kpis[2:] > 1):
            raise ValueError("KPIs must use Mbps, ms and ratios in [0,1]")
        space = self.controller.synthesizer.space
        d = p.decision
        if self.version == 1:
            # Legacy plants can only acknowledge after the measured window. Never
            # claim the controller dispatched a retry after the fact.
            applied = _vector(feedback.get("executed"), space.dim, "executed")
            rejected = not self.controller.readback_ok(p.observation, d.projected, applied)
            if rejected and not np.array_equal(applied, space.neutral()):
                raise ValueError("Unsafe delayed delivery. Use protocol v2 for neutral retry.")
            self.controller.acknowledge(d, p.proposal, applied, retried=rejected)
            p.executed = applied
        elif "executed" in feedback:
            echo = _vector(feedback["executed"], space.dim, "executed")
            if not np.array_equal(echo, p.executed):
                raise ValueError("Feedback differs from acknowledged execution")

        record = {
            "version": self.version,
            "slot": p.slot,
            "observation": p.observation.tolist(),
            "proposal": p.proposal.tolist(),
            "projected": d.projected.tolist(),
            "executed": p.executed.tolist(),
            "kpis": kpis.tolist(),
            "path": d.path,
            "reason": d.reason,
            "fallback": bool(d.fallback),
            "neutral_retry": p.retry,
            "input_supported": d.supported,
            "adjusted_risk": (
                d.adjusted_risk
                if d.adjusted_risk is not None and np.isfinite(d.adjusted_risk)
                else None
            ),
            "intervention": d.intervention,
            "normalized_distance": d.normalized_distance,
            "model_id": d.model_id,
            "calibration_id": d.calibration_id,
            "refresh_index": d.refresh_index,
            "synthesis": d.synthesis,
            "refresh_ms": d.refresh_ms,
            "planning_ms": d.dispatch_ms,
            "deadline_missed": d.deadline_missed,
        }
        line = json.dumps(record, allow_nan=False)
        with self.audit_path.open("a" if p.slot else "x", encoding="utf-8") as stream:
            stream.write(line + "\n")
        self.pending = None

    def handle(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected a JSON object")
        canonical = json.dumps(request, sort_keys=True, allow_nan=False)
        if canonical == self.last_request:
            return self.last_response
        version, slot = request.get("version"), request.get("slot")
        if (
            self.finished
            or type(version) is not int
            or version not in (1, 2)
            or self.version not in (None, version)
        ):
            raise ValueError("Session finished or incompatible protocol version")
        if type(slot) is not int:
            raise ValueError("Slot must be an integer")
        kind = request.get("type", "step")
        if version == 2 and kind == "readback":
            response = self._readback(request)
        elif slot != self.slot:
            raise ValueError(f"Expected slot {self.slot}; duplicate requests must be identical")
        elif kind == "finish":
            if self.pending is None:
                raise ValueError("Cannot finish an empty session")
            self._feedback(request.get("feedback"))
            response = {"version": version, "slot": slot, "finished": True}
            self.finished = True
        elif kind == "step":
            s = self.controller.synthesizer
            n = s.model.input_dim - s.space.dim
            observation = _vector(request.get("observation"), n, "observation", nullable=True)
            if np.isnan(observation).any():
                medians = s.model.feature_median.detach().cpu().numpy()[:n]
                observation = np.where(np.isnan(observation), medians, observation)
            proposal = _vector(request.get("proposal"), s.space.dim, "proposal")
            if not s.space.proposal_valid(proposal):
                raise ValueError("Proposal violates block bounds or steering equalities")
            self._feedback(request.get("feedback"))
            d = self.controller.decide(observation, proposal, slot, defer_delivery=True)
            self.pending = _Pending(slot, observation, proposal, d)
            self.slot += 1
            response = {
                "version": version,
                "slot": slot,
                "action": d.projected.tolist(),
                "fallback": bool(d.fallback),
                "intervention": bool(d.intervention),
                "projection_distance": float(d.distance),
                "reason": d.reason,
            }
            if version == 2:
                response["attempt"] = 0
        else:
            raise ValueError("Unknown request type")
        self.version = version
        self.last_request, self.last_response = canonical, response
        return response
