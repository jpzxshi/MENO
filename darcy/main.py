"""Reproduce the darcy experiment; edit the three configuration dictionaries here."""

import math
import sys
from pathlib import Path
from datetime import datetime
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meno import MENO
import numpy as np
import torch
from train import set_seed, train
from darcy.data import load_data


def main():
    path = Path(__file__).resolve().parent
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Data: put the downloaded sources in data/raw_zipped first.
    data_config = {"mode": 32, "seed": 42, "query_count": 2500}

    # Model: these are the only three normalization switches.
    model_config = {
        "mode": data_config["mode"],
        "global_width": 160,
        "local_width": 160,
        "heads": 10,
        "layers": 4,
        "feedforward": 280,
        "global_position_frequencies": 6,
        "local_fourier_frequencies": 3,
        "normalize_global_moments": True,
        "normalize_inputs": True,
        "normalize_outputs": True,
    }

    # Training: FP32, AdamW, 5% warmup/cosine, physical-space relative MSE.
    train_config = {
        "epochs": 500,
        "batch_size": 4,
        "lr": 1e-3,
        "min_lr": 1.25e-5,
        "weight_decay": 0.011,
        "chunk_size": 5000,
        "eval_every": 25,
        "checkpoint_every": 25,
        "shuffle_seed": None,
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
    """Sum squared errors over all query chunks before taking each case's ratio."""

    def __init__(self, batch_size, device):
        """Initialize per-case scalar error and target-energy accumulators."""
        self.numerator = torch.zeros(batch_size, dtype=torch.float64, device=device)
        self.denominator = torch.zeros_like(self.numerator)

    def update(self, prediction, target):
        """Accumulate scalar error and target energy for one query chunk."""
        prediction, target = prediction.double(), target.double()
        self.numerator += (prediction - target).square().sum((1, 2))
        self.denominator += target.square().sum((1, 2))

    def finalize(self):
        """Return scalar relative MSE and relative L2 for each complete case."""
        mse = self.numerator / self.denominator.clamp_min(1e-30)
        return {"relative_mse": mse, "relative_l2": mse.sqrt()}

    @staticmethod
    def summarize(values):
        """Summarize case means and the relative-L2 standard deviation."""
        return {
            "case_relative_mse": float(np.mean(values["relative_mse"])),
            "case_relative_l2": float(np.mean(values["relative_l2"])),
            "case_relative_l2_std": float(np.std(values["relative_l2"])),
        }

    @staticmethod
    def combine(results):
        """Combine fine/coarse full-case metrics using their case counts."""
        total = sum(result["samples"] for result in results.values())
        # Weight each resolution by its number of complete cases.
        weighted = (
            lambda key: sum(result["samples"] * result[key] for result in results.values())
            / total
        )
        mean = weighted("case_relative_l2")
        second = (
            sum(
                result["samples"]
                * (result["case_relative_l2_std"] ** 2 + result["case_relative_l2"] ** 2)
                for result in results.values()
            )
            / total
        )
        results["combined"] = {
            "samples": total,
            "case_relative_mse": weighted("case_relative_mse"),
            "case_relative_l2": mean,
            "case_relative_l2_std": math.sqrt(max(second - mean**2, 0)),
        }
        return results


def loss(prediction, target):
    """Compute the per-case scalar relative-MSE loss."""
    difference = prediction.float() - target.float()
    relative_mse = (
        difference.square().sum((1, 2)) / target.float().square().sum((1, 2)).clamp_min(1e-30)
    ).mean()
    difference64 = prediction.detach().double() - target.detach().double()
    relative_l2 = (
        (
            difference64.square().sum((1, 2))
            / target.detach().double().square().sum((1, 2)).clamp_min(1e-30)
        )
        .sqrt()
        .mean()
    )
    return relative_mse, {"u_relative_mse": relative_mse, "u_relative_l2": relative_l2}


def score(metrics):
    """Score combined fine/coarse validation metrics."""
    return metrics["combined"]["case_relative_l2"]


if __name__ == "__main__":
    main()
