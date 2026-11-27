"""Shared query sampling, FP32 training and full-case evaluation for the four MENO benchmarks."""

import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def set_seed(seed=42):
    """Seed Python, NumPy and PyTorch and enable deterministic computation."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def query_selection(point_count, query_count, *, seed, epoch, sample_index):
    """Select reproducible uniform points; None requests the complete case."""
    if query_count is None or query_count == point_count:
        return slice(None)
    rng = np.random.default_rng([seed, epoch, sample_index])
    return np.sort(rng.choice(point_count, size=query_count, replace=point_count < query_count))


def train(
    net,
    data,
    output,
    loss_function,
    metric_type,
    score,
    *,
    epochs=500,
    batch_size=1,
    lr=1e-3,
    min_lr=1e-5,
    weight_decay=0.01,
    eval_every=1,
    checkpoint_every=0,
    chunk_size=16384,
    shuffle_seed=None,
    seed=42,
    model_config=None,
):
    """Train from scratch, select using the benchmark split, and evaluate the test cases."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Results: {output}", flush=True)
    config = dict(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        min_lr=min_lr,
        weight_decay=weight_decay,
        eval_every=eval_every,
        checkpoint_every=checkpoint_every,
        chunk_size=chunk_size,
        shuffle_seed=shuffle_seed,
        seed=seed,
        precision="float32",
        deterministic=True,
        loss="physical_per_case_relative_mse",
        optimizer="AdamW",
        betas=[0.9, 0.999],
        epsilon=1e-8,
        warmup_ratio=0.05,
        gradient_clip=1.0,
        model=model_config,
        data=data["metadata"],
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
    )
    data["scaling"].save(output / "scaling.h5")
    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    train_loader = DataLoader(
        data["train"], batch_size=batch_size, shuffle=True, generator=generator, num_workers=0
    )

    def loaders(dataset):
        """Build evaluation loaders for one dataset or grouped datasets."""
        if dataset is None:
            return None
        if isinstance(dataset, dict):
            return {key: loaders(value) for key, value in dataset.items()}
        return DataLoader(dataset, batch_size=1, num_workers=0)

    selection, test = loaders(data["selection"]), loaders(data["test"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * 0.05))
    minimum_ratio = min_lr / lr

    def lr_multiplier(step):
        """Compute the multiplier for 5% linear warmup and cosine decay."""
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = (1 + math.cos(math.pi * min(progress, 1))) / 2
        return minimum_ratio + (1 - minimum_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    device = next(net.parameters()).device

    def move_batch(batch):
        """Move the four batch tensors to the model device."""
        return {
            key: batch[key].to(device)
            for key in ("moments", "coordinates", "functions", "targets")
        }

    def train_one_epoch():
        """Run one training epoch and average its metrics by sample."""
        net.train()
        totals, samples = {}, 0
        for raw_batch in train_loader:
            batch = move_batch(raw_batch)
            optimizer.zero_grad(set_to_none=True)
            normalized, _, _ = net(
                batch["moments"], batch["coordinates"], batch["functions"], chunk_size
            )
            loss, metrics = loss_function(net.denormalize_targets(normalized), batch["targets"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            count = batch["targets"].shape[0]
            for key, value in {"loss": loss, **metrics}.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach().double()) * count
            samples += count
        return {key: value / samples for key, value in totals.items()}

    @torch.no_grad()
    def evaluate(loaders):
        """Evaluate case queries in chunks and combine grouped dataset metrics."""
        if isinstance(loaders, dict):
            return metric_type.combine(
                {key: evaluate(loader) for key, loader in loaders.items()}
            )
        net.eval()
        values, samples = {}, 0
        for raw_batch in loaders:
            state = net.encode_global(raw_batch["moments"].to(device))
            count = raw_batch["moments"].shape[0]
            metrics = metric_type(count, device)
            for start in range(0, raw_batch["coordinates"].shape[1], chunk_size):
                stop = start + chunk_size
                normalized, _, _ = net.decode_local(
                    state,
                    raw_batch["coordinates"][:, start:stop].to(device),
                    raw_batch["functions"][:, start:stop].to(device),
                )
                metrics.update(
                    net.denormalize_targets(normalized), raw_batch["targets"][:, start:stop].to(device)
                )
            for key, value in metrics.finalize().items():
                values.setdefault(key, []).extend(value.cpu().tolist())
            samples += count
        result = {"samples": samples, **metric_type.summarize(values)}
        return result

    best, best_epoch, history, selections = math.inf, epochs, [], []
    start_time = time.perf_counter()

    def save(filename, epoch):
        """Save model weights, epoch and seed to a checkpoint."""
        torch.save(
            {"model_state": net.state_dict(), "epoch": epoch, "seed": seed}, output / filename
        )

    for epoch in range(1, epochs + 1):
        data["train"].set_epoch(epoch)
        training = train_one_epoch()
        validation = None
        if selection is not None and (epoch % eval_every == 0 or epoch == epochs):
            validation = evaluate(selection)
            candidate = score(validation)
            selections.append({"epoch": epoch, "score": candidate, "metrics": validation})
            (output / "selection_metrics.json").write_text(
                json.dumps(selections, indent=2) + "\n", encoding="utf-8"
            )
            if candidate < best:
                best, best_epoch = candidate, epoch
                save("best.pt", epoch)
        if checkpoint_every and (epoch % checkpoint_every == 0 or epoch == epochs):
            save("last.pt", epoch)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{key}": value for key, value in training.items()},
            "selection_score": "" if validation is None else candidate,
            "elapsed_seconds": time.perf_counter() - start_time,
        }
        history.append(row)
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        text = "" if validation is None else f" selection {candidate:.6e}"
        print(f"Epoch {epoch:4d}  loss {training['loss']:.6e}{text}", flush=True)

    checkpoint = "best.pt" if selection is not None else "last.pt"
    if selection is None:
        save(checkpoint, epochs)
    net.load_state_dict(
        torch.load(output / checkpoint, map_location="cpu", weights_only=True)["model_state"]
    )
    report = {
        "checkpoint": checkpoint,
        "selected_epoch": best_epoch,
        "seed": seed,
        "selection_split": data["metadata"]["selection_split"],
        "metrics": evaluate(test),
    }
    (output / "test_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report

