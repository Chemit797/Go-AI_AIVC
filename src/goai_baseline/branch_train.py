"""Train the initial background + calibration + response model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audit import audit_inputs
from .branch import BranchFeatureBuilder, branch_targets
from .config import BaselineConfig, load_config
from .evaluate import evaluate_predictor, write_evaluation
from .loss import masked_mse
from .manifest import write_manifest
from .model import ThreeBranchModel
from .preprocess import feature_contract, prepare_data
from .train import default_run_dir, resolve_device, set_seed


VARIANT = "initial_three_branch"


def predict_with_branch_model(
    model: ThreeBranchModel,
    builder: BranchFeatureBuilder,
    metadata: pd.DataFrame,
    sample_ids: pd.Index,
    proteins: list[str],
    device: torch.device,
) -> pd.DataFrame:
    model.eval()
    response, background, observation, treatment = builder.transform(
        metadata.loc[sample_ids]
    )
    with torch.no_grad():
        values = model(
            torch.from_numpy(response).to(device),
            torch.from_numpy(background).to(device),
            torch.from_numpy(observation).to(device),
            torch.from_numpy(treatment).to(device),
        ).cpu().numpy()
    return pd.DataFrame(values, index=sample_ids, columns=proteins)


def train_branch_model(
    config: BaselineConfig, run_dir: str | Path | None = None
) -> Path:
    audit_inputs(config)
    set_seed(config.model.seed)
    device = resolve_device(config.model.device)
    data = prepare_data(config)
    output = Path(run_dir) if run_dir is not None else default_run_dir(config, VARIANT)
    output.mkdir(parents=True, exist_ok=False)

    builder = BranchFeatureBuilder().fit(data.metadata, data.y_log2, data.train_ids)
    response, background, observation, treatment = builder.transform(
        data.metadata.loc[data.train_ids]
    )
    target = data.y_log2.loc[data.train_ids].fillna(0.0).to_numpy(dtype=np.float32)
    mask = data.mask.loc[data.train_ids].to_numpy(dtype=np.float32)
    background_mask, response_target, response_mask, target_summary = branch_targets(
        data
    )
    tensors = [
        torch.from_numpy(values).to(device)
        for values in (
            response,
            background,
            observation,
            treatment,
            target,
            mask,
            background_mask,
            response_target,
            response_mask,
        )
    ]
    (
        response_inputs,
        background_inputs,
        observation_inputs,
        treatment_inputs,
        targets,
        masks,
        background_masks,
        response_targets,
        response_masks,
    ) = tensors

    model = ThreeBranchModel(
        response_input_dim=response.shape[1],
        background_input_dim=background.shape[1],
        observation_input_dim=observation.shape[1],
        output_dim=len(data.proteins),
        hidden_dim=max(1, config.model.hidden_dim // 2),
        response_rank=config.model.response_rank,
        calibration_rank=config.model.calibration_rank,
        dropout=config.model.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.model.learning_rate)
    history: list[dict[str, float | int]] = []
    for epoch in range(1, config.model.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        background_prediction, calibration_prediction, response_prediction = (
            model.components(
                response_inputs, background_inputs, observation_inputs
            )
        )
        absolute_prediction = (
            background_prediction
            + calibration_prediction
            + treatment_inputs * response_prediction
        )
        absolute_loss = masked_mse(absolute_prediction, targets, masks)
        background_loss = masked_mse(
            background_prediction + calibration_prediction,
            targets,
            background_masks,
        )
        response_loss = masked_mse(
            response_prediction, response_targets, response_masks
        )
        loss = (
            config.model.absolute_weight * absolute_loss
            + config.model.background_weight * background_loss
            + config.model.response_weight * response_loss
        )
        loss.backward()
        optimizer.step()
        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "absolute_mse": float(absolute_loss.detach().cpu()),
                "background_mse": float(background_loss.detach().cpu()),
                "response_mse": float(response_loss.detach().cpu()),
            }
        )
        if epoch == 1 or epoch % 10 == 0 or epoch == config.model.epochs:
            row = history[-1]
            print(
                f"epoch={epoch:03d} loss={row['loss']:.6f} "
                f"absolute={row['absolute_mse']:.6f} "
                f"background={row['background_mse']:.6f} "
                f"response={row['response_mse']:.6f}"
            )

    model_kwargs = {
        "response_input_dim": response.shape[1],
        "background_input_dim": background.shape[1],
        "observation_input_dim": observation.shape[1],
        "output_dim": len(data.proteins),
        "hidden_dim": max(1, config.model.hidden_dim // 2),
        "response_rank": config.model.response_rank,
        "calibration_rank": config.model.calibration_rank,
        "dropout": config.model.dropout,
    }
    checkpoint = {
        "model_type": "three_branch",
        "variant": VARIANT,
        "model_state_dict": model.state_dict(),
        "model_kwargs": model_kwargs,
        "feature_state": builder.state_dict(),
        "proteins": data.proteins,
        "target_scale": "log2",
    }
    torch.save(checkpoint, output / "checkpoint.pt")
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    with (output / "feature_contract.json").open("w", encoding="utf-8") as handle:
        json.dump(feature_contract(data, config), handle, ensure_ascii=False, indent=2)
    with (output / "feature_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(builder.summary(), handle, ensure_ascii=False, indent=2)

    def predictor(ids: pd.Index) -> pd.DataFrame:
        return predict_with_branch_model(
            model, builder, data.metadata, ids, data.proteins, device
        )

    report, protein_report = evaluate_predictor(data, predictor, VARIANT)
    write_evaluation(output, report, protein_report)
    write_manifest(
        output / "manifest.json",
        config,
        {
            "variant": VARIANT,
            "model_type": "background_plus_calibration_plus_response",
            "device": str(device),
            "model_parameter_count": int(
                sum(parameter.numel() for parameter in model.parameters())
            ),
            "loss_weights": {
                "absolute": config.model.absolute_weight,
                "background": config.model.background_weight,
                "response": config.model.response_weight,
            },
            **target_summary,
        },
    )
    print(report.to_string(index=False))
    print(f"Wrote run: {output.resolve()}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the initial three-branch model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    train_branch_model(load_config(args.config), args.run_dir)


if __name__ == "__main__":
    main()
