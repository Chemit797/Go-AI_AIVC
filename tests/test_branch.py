from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from goai_baseline.branch import BranchFeatureBuilder, branch_targets
from goai_baseline.config import load_config
from goai_baseline.model import ThreeBranchModel
from goai_baseline.preprocess import prepare_data

from .conftest import write_config


def test_branch_feature_blocks_and_targets(tmp_path):
    data = prepare_data(load_config(write_config(tmp_path)))
    builder = BranchFeatureBuilder().fit(data.metadata, data.y_log2, data.train_ids)
    response, background, observation, treatment = builder.transform(
        data.metadata.loc[data.train_ids]
    )
    background_mask, response_target, response_mask, summary = branch_targets(data)

    assert response.shape[0] == background.shape[0] == observation.shape[0] == 3
    assert treatment.shape == (3, 1)
    assert np.allclose(observation.mean(axis=0), 0.0)
    assert background_mask.shape == response_target.shape == response_mask.shape
    assert summary["n_train_controls"] == 1
    assert summary["n_matched_train_treatments"] == 1

    unseen = data.metadata.loc[["val_both"]].copy()
    unseen["instrument"] = "unseen_instrument"
    unseen["Yeast_cell_plate"] = "unseen_plate"
    _, _, unseen_observation, _ = builder.transform(unseen)
    assert np.allclose(unseen_observation, 0.0)


def test_three_branch_reconstruction():
    model = ThreeBranchModel(5, 3, 2, 4, hidden_dim=6, response_rank=2, calibration_rank=2)
    model.eval()
    response_inputs = torch.randn(3, 5)
    background_inputs = torch.randn(3, 3)
    observation_inputs = torch.randn(3, 2)
    treatment = torch.tensor([[0.0], [1.0], [1.0]])
    background, calibration, response = model.components(
        response_inputs, background_inputs, observation_inputs
    )
    prediction = model(
        response_inputs, background_inputs, observation_inputs, treatment
    )
    assert torch.allclose(
        prediction, background + calibration + treatment * response
    )
