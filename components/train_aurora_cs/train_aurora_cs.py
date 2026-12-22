"""Pipeline component: train AuroraCS's conditioning network (forcing encoder + per-block
adapters) and register the result as a model asset.

Builds the "AuroraSmallPretrained" AuroraCS, freezes the wrapped Aurora, and trains on one-step
prediction: for every adjacent triple of 6-hourly steps found in `era5_data`, a 2-step history
window (the first two steps) is fed through a single forward pass and compared against the
ground-truth third step, using the forcings given with `--forcing` (see `aurora_cs.forcing`) for
the matching values; the model is conditioned on exactly those. A forcing with no value at a step is masked out for that example, and `--forcing-dropout` also masks
each forcing at random so the model learns to work without it. This is teacher-forced,
single-step training - no autoregressive rollout.
"""

import argparse
import logging
import random
import tempfile
from datetime import date
from pathlib import Path

import mlflow
import pandas as pd
import torch
import xarray as xr

from aurora_cs import AuroraCS, configure_mlflow_auth, save_checkpoint
from aurora_cs.forcing import model_config as forcing_model_config
from aurora_cs.forcing import parse_forcing_arg, read_forcing_series
from aurora_cs.training_checkpoint import (
    check_writable,
    load_latest_training_state,
    open_checkpoint_store,
    restore_training_state,
    save_training_state,
)

from training_constants import CHECKPOINT, MODEL_CONFIG, SIX_HOURS, STATIC_VAR_MAP
from training_data import (
    count_missing_forcings,
    discover_examples,
    example_trajectory,
    find_incomplete_shards,
    forcings_by_example,
    load_example,
    require_finite,
)
from training_losses import LOSS_KINDS, compute_loss

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


def register_model(model: AuroraCS, config: dict, model_name: str) -> None:
    """Log `model` (weights + `config`, see `save_checkpoint`) to the active run and register it."""
    with tempfile.TemporaryDirectory() as tmp:
        save_checkpoint(model, config, tmp)
        mlflow.log_artifacts(tmp, artifact_path="model")
    mlflow.register_model(f"{mlflow.active_run().info.artifact_uri}/model", model_name)


def parse_date(value: str) -> date | None:
    """Accept an ISO date or the command job template's explicit unbounded default."""
    return None if value == "unbounded" else date.fromisoformat(value)


def epoch_order(
    examples: list[pd.Timestamp], epoch: int, samples_per_epoch: int | None = None
) -> list[pd.Timestamp]:
    """The examples visited in `epoch`, in order. Seeded by `epoch` alone, so a resumed run
    visits exactly what an uninterrupted one would.

    By default that is every example, shuffled. With `samples_per_epoch`, it is that many
    examples drawn uniformly at random without replacement, freshly for each epoch.
    """
    rng = random.Random(epoch)
    if samples_per_epoch is None:
        order = list(examples)
        rng.shuffle(order)
        return order
    if samples_per_epoch > len(examples):
        raise ValueError(
            f"samples_per_epoch={samples_per_epoch} exceeds the {len(examples)} available examples."
        )
    return rng.sample(examples, samples_per_epoch)


def drop_forcings(
    mask: torch.Tensor, probability: float, epoch: int, cur_t: pd.Timestamp
) -> torch.Tensor:
    """`mask` with each forcing additionally dropped with `probability`.

    Seeded by `epoch` and `cur_t` alone, so a resumed run drops exactly what an uninterrupted
    one would. Every forcing may be dropped at once.
    """
    if probability == 0:
        return mask
    rng = random.Random(f"{epoch}/{cur_t}")
    dropped = [rng.random() < probability for _ in range(mask.shape[-1])]
    return mask & ~torch.tensor(dropped, dtype=torch.bool, device=mask.device)


def train_loop(
    model: AuroraCS,
    optimizer: torch.optim.Optimizer,
    examples: list[pd.Timestamp],
    get_example,
    epochs: int,
    *,
    checkpoint_dir: str | None = None,
    checkpoint_every: int = 2000,
    fingerprint: dict | None = None,
    loss_kind: str = "raw",
    samples_per_epoch: int | None = None,
    forcing_dropout: float = 0.0,
    checkpoint_fs=None,
) -> None:
    """Train for `epochs`, resuming from the newest checkpoint in `checkpoint_dir` if present.

    Each epoch visits the examples chosen by `epoch_order`. `get_example(cur_t)` returns
    `(batch, forcing, forcing_mask, target)`; each forcing is further masked out with
    probability `forcing_dropout`.
    """
    if samples_per_epoch is not None and samples_per_epoch > len(examples):
        raise ValueError(
            f"samples_per_epoch={samples_per_epoch} exceeds the {len(examples)} available examples."
        )
    fingerprint = fingerprint or {}
    epoch_loss, position, global_step, start_epoch = 0.0, 0, 0, 0
    if checkpoint_dir:
        device = next(model.parameters()).device
        state = load_latest_training_state(checkpoint_dir, device, checkpoint_fs)
        if state:
            restore_training_state(state, model, optimizer, fingerprint)
            start_epoch, position = state["epoch"], state["position"]
            global_step, epoch_loss = state["global_step"], state["epoch_loss"]
            logger.info(f"Resumed at epoch {start_epoch}, example {position}, step {global_step}.")
    last_saved = global_step if checkpoint_dir else None

    def save(epoch: int, position: int) -> None:
        nonlocal last_saved
        save_training_state(
            checkpoint_dir, model, optimizer, epoch=epoch, position=position,
            global_step=global_step, epoch_loss=epoch_loss, fingerprint=fingerprint,
            fs=checkpoint_fs,
        )
        last_saved = global_step

    for epoch in range(start_epoch, epochs):
        order = epoch_order(examples, epoch, samples_per_epoch)
        for i in range(position, len(order)):
            cur_t = order[i]
            batch, forcing, forcing_mask, target = get_example(cur_t)
            forcing_mask = drop_forcings(forcing_mask, forcing_dropout, epoch, cur_t)
            optimizer.zero_grad()
            pred = model(batch, forcing=forcing, forcing_mask=forcing_mask)
            loss = compute_loss(pred, target, loss_kind)
            loss.backward()
            for name, param in model.named_parameters():
                if param.grad is not None:
                    require_finite(
                        param.grad,
                        f"gradient.{name}, epoch={epoch}, step={global_step}, "
                        f"target time={cur_t + SIX_HOURS}",
                    )
            optimizer.step()
            mlflow.log_metric("loss", loss.item(), step=global_step)
            epoch_loss += loss.item()
            global_step += 1
            if checkpoint_dir and global_step % checkpoint_every == 0:
                save(epoch, i + 1)
        if checkpoint_dir and last_saved != global_step:
            save(epoch, len(order))
        mean_loss = epoch_loss / len(order)
        mlflow.log_metric("epoch_loss", mean_loss, step=epoch)
        logger.info(f"  epoch {epoch}: mean loss = {mean_loss:.6f}")
        epoch_loss, position = 0.0, 0


def parse_samples_per_epoch(value: str) -> int:
    """Validate the number of samples per epoch is a positive integer."""
    try:
        count = int(value)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got '{value}'")
    return count


def parse_probability(value: str) -> float:
    """Validate a probability in [0, 1]."""
    try:
        probability = float(value)
    except ValueError:
        probability = -1.0
    if not 0.0 <= probability <= 1.0:
        raise argparse.ArgumentTypeError(f"expected a probability in [0, 1], got '{value}'")
    return probability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--era5-data", required=True)
    parser.add_argument(
        "--forcing",
        action="append",
        type=parse_forcing_arg,
        required=True,
        metavar="NAME=PATH",
        help="A forcing and the CSV of its source series; repeat for each forcing. The model "
        "is conditioned on exactly these forcings.",
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--checkpoint-dir",
        help="Local folder for resumable checkpoints; training resumes from the newest one found.",
    )
    parser.add_argument(
        "--checkpoint-prefix",
        help="Blob path prefix for resumable checkpoints, written as the compute's identity. "
        "Needs --checkpoint-account and --checkpoint-container.",
    )
    parser.add_argument("--checkpoint-account", help="Storage account holding the checkpoints.")
    parser.add_argument("--checkpoint-container", help="Blob container holding the checkpoints.")
    parser.add_argument("--checkpoint-every", type=int, default=2000, help="Steps between checkpoints.")
    parser.add_argument(
        "--samples-per-epoch",
        type=parse_samples_per_epoch,
        default=None,
        help="Examples drawn uniformly at random (without replacement) for each epoch. "
        "Omit to use every example, shuffled.",
    )
    parser.add_argument(
        "--loss",
        choices=LOSS_KINDS,
        default="raw",
        help="'raw': MSE in physical units. 'normalised': per-variable/level scaled, "
        "latitude-weighted, surface and atmosphere weighted equally.",
    )
    parser.add_argument(
        "--forcing-dropout",
        type=parse_probability,
        default=0.1,
        help="Probability of masking out each forcing, independently, for each training example.",
    )
    parser.add_argument(
        "--start-date", type=parse_date, help="First training date, inclusive (YYYY-MM-DD)."
    )
    parser.add_argument(
        "--end-date", type=parse_date, help="Last training date, inclusive (YYYY-MM-DD)."
    )
    args = parser.parse_args()
    if args.start_date is not None and args.end_date is not None and args.start_date > args.end_date:
        parser.error("--start-date must be on or before --end-date")
    try:
        checkpoint_fs, checkpoint_path = open_checkpoint_store(
            args.checkpoint_dir,
            prefix=args.checkpoint_prefix,
            account=args.checkpoint_account,
            container=args.checkpoint_container,
        )
    except ValueError as e:
        parser.error(str(e))

    configure_mlflow_auth()
    if checkpoint_fs is not None:
        # Before any data loading or training, so a permission or network problem shows up now.
        check_writable(checkpoint_fs, checkpoint_path)
        logger.info(f"Checkpoints: {checkpoint_path} (writable)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    era5_data = Path(args.era5_data)
    series = read_forcing_series(args.forcing)
    model_config = {**MODEL_CONFIG, **forcing_model_config(list(series))}

    cache: dict = {}
    static = xr.open_zarr(str(era5_data / "static.zarr"), chunks=None)
    for name in STATIC_VAR_MAP.values():
        require_finite(torch.as_tensor(static[name].values), f"ERA5 static.{name}")
    examples = discover_examples(era5_data, cache, args.start_date, args.end_date)
    if not examples:
        raise RuntimeError(
            "No adjacent-triple training examples found in the selected date range - "
            "era5_data needs at least 3 consecutive 6-hourly steps within that range."
        )
    logger.info(f"Found {len(examples)} training example(s) in {era5_data}.")
    logger.info(
        f"Training history/target coverage: {examples[0] - SIX_HOURS} to "
        f"{examples[-1] + SIX_HOURS}."
    )
    trajectory = example_trajectory(series, examples)
    forcings = forcings_by_example(trajectory, examples)
    for name, missing in count_missing_forcings(trajectory).items():
        logger.info(f"Forcing '{name}' is missing for {missing} of {len(examples)} example(s).")
    problems = find_incomplete_shards(era5_data, examples)
    if problems:
        details = "; ".join(f"{shard}: {', '.join(issues)}" for shard, issues in problems.items())
        raise RuntimeError(
            f"{len(problems)} ERA5 shard(s) in the training window are incomplete: {details}. "
            "Fetch those months again with fetch_era5, or narrow --start-date/--end-date."
        )

    logger.info("Building AuroraCS (AuroraSmallPretrained config) and loading its checkpoint...")
    model = AuroraCS(**model_config).to(device)
    model.aurora.load_checkpoint(name=CHECKPOINT)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)

    per_epoch = args.samples_per_epoch or len(examples)
    logger.info(
        f"Training for {args.epochs} epoch(s) of {per_epoch} example(s) each, "
        f"from {len(examples)} available..."
    )
    # `epochs` is deliberately excluded so a finished run's checkpoint can be extended.
    fingerprint = {
        "lr": args.lr,
        "num_examples": len(examples),
        "first_example": str(examples[0]),
        "last_example": str(examples[-1]),
        "model_config": model_config,
        "forcing_dropout": args.forcing_dropout,
        # Omitted for the original loss, so checkpoints made before `--loss` existed still resume.
        **({"loss": args.loss} if args.loss != "raw" else {}),
        # Omitted when every example is used, so checkpoints made before `--samples-per-epoch`
        # existed still resume. Changing it changes which examples an epoch visits, so a
        # checkpoint's position would no longer mean the same.
        **({"samples_per_epoch": args.samples_per_epoch} if args.samples_per_epoch else {}),
    }
    train_loop(
        model,
        optimizer,
        examples,
        lambda cur_t: load_example(era5_data, cache, static, forcings, cur_t, device),
        args.epochs,
        checkpoint_dir=checkpoint_path,
        checkpoint_fs=checkpoint_fs,
        checkpoint_every=args.checkpoint_every,
        fingerprint=fingerprint,
        loss_kind=args.loss,
        samples_per_epoch=args.samples_per_epoch,
        forcing_dropout=args.forcing_dropout,
    )

    logger.info(f"Registering trained model as '{args.model_name}'...")
    register_model(model, model_config, args.model_name)
    logger.info("Done.")


if __name__ == "__main__":
    main()
