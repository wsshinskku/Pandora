"""Train-scaled, block-normalized support and one-sided risk margins (Sec. IV-C)."""

from hashlib import sha256

import numpy as np
from scipy.spatial import cKDTree

from .actions import ActionSpace


class RiskCalibrator:
    def __init__(self, config, enabled=True):
        self.config, self.enabled = config, enabled
        self.fitted = False

    def fit(self, model, episode, space=None):
        self.fitted = False
        if episode.split != "calibration":
            raise ValueError("Calibration must use a disjoint calibration episode")
        x = episode.features
        if len(x) < 2:
            raise ValueError("Leave-one-out support requires at least two calibration samples")
        self.obs_dim = episode.observations.shape[1]
        if (
            self.obs_dim < 1
            or int(model.observation_dim) != self.obs_dim
            or model.input_dim != x.shape[1]
        ):
            raise ValueError("Calibration requires a fitted model with matching features")
        if space is None:
            # Legacy call without action layout assumes the paper's two cells, three slices.
            space = ActionSpace((episode.executed.shape[1] - 3) // 3, 2)
        if space.dim != episode.executed.shape[1] or space.users < 1:
            raise ValueError("Pass the matching ActionSpace for calibration")

        # Multiplying each standardized coordinate by its own square-root weight
        # turns plain Euclidean distance into the metric in Sec. IV-C.
        self.mean = model.feature_mean.detach().cpu().numpy().copy()
        self.scale = model.feature_scale.detach().cpu().numpy().copy()
        self.median = model.feature_median.detach().cpu().numpy().copy()
        self.weights = np.sqrt(
            np.r_[np.full(self.obs_dim, 1 / self.obs_dim), space.weights([1 / 3] * 3)]
        )
        reference = self._coordinates(x)
        self.tree = cKDTree(reference)
        # The second neighbor gives the closest other row, including duplicate rows.
        distances = self.tree.query(reference, k=2)[0][:, 1]
        self.threshold = float(
            np.quantile(distances, self.config.support_quantile, method="higher")
        )
        _, p = model.predict(x)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite calibration probabilities")
        labels = (episode.kpis[:, 3] > self.config.epsilon).astype(float)
        self.margin = (
            max(0.0, float(np.quantile(labels - p, 1 - self.config.delta_cal, method="higher")))
            if self.enabled
            else 0.0
        )

        # Bind the envelope to the precise local model, scaler and calibration state.
        tag = sha256()
        for name, value in sorted(model.state_dict().items()):
            tag.update(name.encode())
            tag.update(value.detach().cpu().numpy().tobytes())
        self.model_id = tag.hexdigest()
        tag.update(reference.tobytes())
        tag.update(np.asarray([self.threshold, self.margin], dtype=float).tobytes())
        self.calibration_id = tag.hexdigest()
        self.fitted = True
        return self

    def _coordinates(self, features):
        x = np.asarray(features, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != len(self.mean)
            or np.isinf(x).any()
            or np.isnan(x[:, self.obs_dim :]).any()
        ):
            raise ValueError("Invalid support-query features")
        return (np.where(np.isnan(x), self.median, x) - self.mean) / self.scale * self.weights

    def distance(self, features):
        if not self.fitted:
            raise RuntimeError("Calibrator has not been fitted")
        return self.tree.query(self._coordinates(features), k=1)[0]

    def supported(self, features):
        return self.distance(features) <= self.threshold + 1e-10

    def upper_risk(self, probabilities):
        if not self.fitted:
            raise RuntimeError("Calibrator has not been fitted")
        return np.clip(np.asarray(probabilities) + self.margin, 0, 1)
