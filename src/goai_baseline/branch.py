"""Features and supervision for the initial three-branch model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .controls import exact_control_predictions
from .features import FeatureBuilder, _categories, _one_hot
from .preprocess import PreprocessedData
from .schema import (
    DATA_SOURCE,
    INSTRUMENT,
    MEDIUM,
    PLATE,
    STRAIN,
    TEMPERATURE,
    TIME,
    control_mask,
    treatment_mask,
)


BACKGROUND_FIELDS = (STRAIN, MEDIUM, TEMPERATURE, TIME)
OBSERVATION_FIELDS = (DATA_SOURCE, INSTRUMENT, PLATE)


@dataclass
class BranchFeatureBuilder:
    """Keep biological condition and measurement context in separate blocks."""

    response_builder: FeatureBuilder = field(
        default_factory=lambda: FeatureBuilder("p0_onehot")
    )
    background_categories: dict[str, list[str]] = field(default_factory=dict)
    observation_categories: dict[str, list[str]] = field(default_factory=dict)
    observation_center: np.ndarray | None = None

    def fit(
        self,
        metadata: pd.DataFrame,
        y_log2: pd.DataFrame,
        train_ids: pd.Index,
    ) -> "BranchFeatureBuilder":
        train_metadata = metadata.loc[train_ids]
        self.response_builder.fit(metadata, y_log2, train_ids)
        self.background_categories = {
            field: _categories(train_metadata[field]) for field in BACKGROUND_FIELDS
        }
        self.observation_categories = {
            field: _categories(train_metadata[field]) for field in OBSERVATION_FIELDS
        }
        observation = self._observation_one_hot(train_metadata)
        self.observation_center = observation.mean(axis=0, dtype=np.float64).astype(
            np.float32
        )
        return self

    def _observation_one_hot(self, metadata: pd.DataFrame) -> np.ndarray:
        return np.concatenate(
            [
                _one_hot(metadata[field], self.observation_categories[field])
                for field in OBSERVATION_FIELDS
            ],
            axis=1,
            dtype=np.float32,
        )

    def transform(
        self, metadata: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.background_categories or self.observation_center is None:
            raise RuntimeError("BranchFeatureBuilder must be fit before transform")
        response = self.response_builder.transform(metadata)
        background = np.concatenate(
            [
                _one_hot(metadata[field], self.background_categories[field])
                for field in BACKGROUND_FIELDS
            ],
            axis=1,
            dtype=np.float32,
        )
        observation = self._observation_one_hot(metadata)
        start = 0
        for field in OBSERVATION_FIELDS:
            end = start + len(self.observation_categories[field])
            known = metadata[field].astype(str).isin(
                self.observation_categories[field]
            ).to_numpy()
            observation[~known, start:end] = self.observation_center[start:end]
            start = end
        observation -= self.observation_center
        treatment = treatment_mask(metadata).to_numpy(dtype=np.float32)[:, None]
        return response, background, observation, treatment

    def state_dict(self) -> dict[str, object]:
        return {
            "response_feature_state": self.response_builder.state_dict(),
            "background_categories": self.background_categories,
            "observation_categories": self.observation_categories,
            "observation_center": self.observation_center,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "BranchFeatureBuilder":
        builder = cls(
            response_builder=FeatureBuilder.from_state_dict(
                dict(state["response_feature_state"])
            )
        )
        builder.background_categories = {
            str(name): list(values)
            for name, values in dict(state["background_categories"]).items()
        }
        builder.observation_categories = {
            str(name): list(values)
            for name, values in dict(state["observation_categories"]).items()
        }
        builder.observation_center = np.asarray(
            state["observation_center"], dtype=np.float32
        )
        return builder

    def summary(self) -> dict[str, object]:
        return {
            "response_input_dim": self.response_builder.summary()["total_input_dim"],
            "background_input_dim": sum(
                len(values) for values in self.background_categories.values()
            ),
            "observation_input_dim": sum(
                len(values) for values in self.observation_categories.values()
            ),
            "background_fields": list(BACKGROUND_FIELDS),
            "observation_fields": list(OBSERVATION_FIELDS),
        }


def branch_targets(
    data: PreprocessedData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build control-background and matched fold-change targets on train rows."""
    train_ids = data.train_ids
    observed = data.mask.loc[train_ids].to_numpy(dtype=np.float32)
    background_mask = np.zeros_like(observed)
    response_target = np.zeros_like(observed)
    response_mask = np.zeros_like(observed)
    positions = {sample_id: row for row, sample_id in enumerate(train_ids)}

    controls = train_ids[control_mask(data.metadata.loc[train_ids]).to_numpy()]
    if len(controls) == 0:
        raise ValueError("The three-branch model requires at least one train control")
    control_rows = [positions[sample_id] for sample_id in controls]
    background_mask[control_rows] = observed[control_rows]
    response_mask[control_rows] = observed[control_rows]

    treatments = train_ids[treatment_mask(data.metadata.loc[train_ids]).to_numpy()]
    matched = exact_control_predictions(
        data.metadata, data.y_log2, treatments, train_ids
    )
    matched_treatments = treatments[matched.has_exact_match.to_numpy()]
    if len(matched_treatments):
        delta = (
            data.y_log2.loc[matched_treatments]
            - matched.predictions.loc[matched_treatments]
        )
        treatment_rows = [positions[sample_id] for sample_id in matched_treatments]
        response_target[treatment_rows] = delta.fillna(0.0).to_numpy(
            dtype=np.float32
        )
        response_mask[treatment_rows] = delta.notna().to_numpy(dtype=np.float32)

    return background_mask, response_target, response_mask, {
        "n_train_controls": int(len(controls)),
        "n_matched_train_treatments": int(len(matched_treatments)),
        "n_background_targets": int(background_mask.sum()),
        "n_response_targets": int(response_mask.sum()),
    }
