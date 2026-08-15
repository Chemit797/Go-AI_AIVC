"""The fixed two-hidden-layer MLP from the document baseline."""

from __future__ import annotations

import torch
from torch import nn


class ConditionMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class ThreeBranchModel(nn.Module):
    """Factorise an observed proteome into background, calibration and response."""

    def __init__(
        self,
        response_input_dim: int,
        background_input_dim: int,
        observation_input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        response_rank: int = 64,
        calibration_rank: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.background_network = nn.Sequential(
            nn.Linear(background_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        self.response_encoder = nn.Sequential(
            nn.Linear(response_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, response_rank),
        )
        self.response_decoder = nn.Linear(response_rank, output_dim, bias=False)
        self.calibration_encoder = nn.Linear(observation_input_dim, calibration_rank, bias=False)
        self.calibration_decoder = nn.Linear(calibration_rank, output_dim, bias=False)

    def components(
        self,
        response_inputs: torch.Tensor,
        background_inputs: torch.Tensor,
        observation_inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        background = self.background_network(background_inputs)
        calibration = self.calibration_decoder(self.calibration_encoder(observation_inputs))
        response = self.response_decoder(self.response_encoder(response_inputs))
        return background, calibration, response

    def forward(
        self,
        response_inputs: torch.Tensor,
        background_inputs: torch.Tensor,
        observation_inputs: torch.Tensor,
        is_treatment: torch.Tensor,
    ) -> torch.Tensor:
        background, calibration, response = self.components(
            response_inputs, background_inputs, observation_inputs
        )
        return background + calibration + is_treatment * response
