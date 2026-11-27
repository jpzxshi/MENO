"""Reproduce the ahmed experiment; edit the three configuration dictionaries here."""

import sys
from pathlib import Path
from datetime import datetime
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meno import MENO
import numpy as np
import torch
from train import set_seed, train
from ahmed.data import load_data


def main():
    path = Path(__file__).resolve().parent
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Data: put the downloaded sources in data/raw_zipped first.
    data_config = {"mode": 16, "seed": 42, "query_count": 16384}

    # Model: these are the only three normalization switches.
    model_config = {
        "mode": data_config["mode"],
        "global_width": 512,
        "local_width": 512,
        "heads": 8,
        "layers": 6,
        "feedforward": 256,
        "global_position_frequencies": 4,
        "local_fourier_frequencies": 6,
        "normalize_global_moments": True,
        "normalize_inputs": True,
        "normalize_outputs": True,
    }

    # Training: FP32, AdamW, 5% warmup/cosine, physical-space relative MSE.
    train_config = {
        "epochs": 500,
        "batch_size": 1,
        "lr": 1e-3,
        "min_lr": 3e-5,
        "weight_decay": 0.01,
        "chunk_size": 16384,
        "eval_every": 1,
        "checkpoint_every": 0,
        "shuffle_seed": 42,
        "seed": 42,
    }

    set_seed(train_config["seed"])
    data = load_data(path / "data", **data_config)
    model_config = {**data["model"], **model_config}
    net = MENO(scaling=data["scaling"], **model_config).to(device)
    return train(
        net,
        data,
        path / "result" / f"seed42_{datetime.now():%Y%m%d-%H%M%S-%f}_{uuid4().hex[:8]}",
        loss,
        Metrics,
        score,
        model_config=model_config,
        **train_config,
    )


class Metrics:
    """Pressure, vector, and vector-magnitude relative L2, averaged by case."""

    def __init__(self, batch_size, device):
        """Initialize per-case pressure, vector and magnitude error accumulators."""
        self.numerator = torch.zeros(batch_size, 3, dtype=torch.float64, device=device)
        self.denominator = torch.zeros_like(self.numerator)

    def update(self, prediction, target):
        """Accumulate pressure, vector and magnitude errors for one query chunk."""
        difference = (prediction - target).double()
        prediction, target = prediction.double(), target.double()
        magnitude = torch.linalg.vector_norm(prediction[..., 1:], dim=2)
        target_magnitude = torch.linalg.vector_norm(target[..., 1:], dim=2)
        self.numerator += torch.stack(
            (
                difference[..., 0].square().sum(1),
                difference[..., 1:].square().sum((1, 2)),
                (magnitude - target_magnitude).square().sum(1),
            ),
            dim=1,
        )
        self.denominator += torch.stack(
            (
                target[..., 0].square().sum(1),
                target[..., 1:].square().sum((1, 2)),
                target_magnitude.square().sum(1),
            ),
            dim=1,
        )

    def finalize(self):
        """Return pressure, vector and magnitude relative L2 for each case."""
        errors = (self.numerator / self.denominator.clamp_min(1e-30)).sqrt()
        return dict(zip(("p", "vector", "magnitude"), errors.unbind(1)))

    @staticmethod
    def summarize(values):
        """Average full-case pressure, vector and magnitude relative L2."""
        return {
            f"case_{key}_relative_l2": float(np.mean(value)) for key, value in values.items()
        }


def loss(prediction, target):
    """Compute equally weighted pressure and vector relative-MSE loss."""
    difference = prediction.float() - target.float()
    group_errors = []
    for group in ([0], [1, 2, 3]):
        group_errors.append(
            difference[..., group].square().sum((1, 2))
            / target.float()[..., group].square().sum((1, 2)).clamp_min(1e-30)
        )
    means = torch.stack(group_errors, dim=1).mean(0)
    prediction64, target64 = prediction.detach().double(), target.detach().double()
    difference64 = prediction64 - target64
    p_l2 = (
        (
            difference64[..., 0].square().sum(1)
            / target64[..., 0].square().sum(1).clamp_min(1e-30)
        )
        .sqrt()
        .mean()
    )
    vector_l2 = (
        (
            difference64[..., 1:].square().sum((1, 2))
            / target64[..., 1:].square().sum((1, 2)).clamp_min(1e-30)
        )
        .sqrt()
        .mean()
    )
    magnitude = torch.linalg.vector_norm(prediction64[..., 1:], dim=2)
    target_magnitude = torch.linalg.vector_norm(target64[..., 1:], dim=2)
    magnitude_l2 = (
        (
            (magnitude - target_magnitude).square().sum(1)
            / target_magnitude.square().sum(1).clamp_min(1e-30)
        )
        .sqrt()
        .mean()
    )
    return means.mean(), {
        "p_relative_mse": means[0],
        "vector_relative_mse": means[1],
        "p_relative_l2": p_l2,
        "vector_relative_l2": vector_l2,
        "magnitude_relative_l2": magnitude_l2,
    }


def score(metrics):
    """Score the sum of pressure and vector relative L2."""
    return metrics["case_p_relative_l2"] + metrics["case_vector_relative_l2"]


if __name__ == "__main__":
    main()
