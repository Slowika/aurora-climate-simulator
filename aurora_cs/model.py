"""The `AuroraCS` model: a frozen Aurora conditioned on a vector of scalar forcing terms."""

from datetime import timedelta
from typing import Optional, Sequence

import torch
import torch.nn as nn
from aurora import Aurora, Batch, Swin3DBlockAdapter, Swin3DResidualAdapter

__all__ = ["AuroraCS"]


class AuroraCS(nn.Module):
    """Aurora with a small trainable pathway that conditions every Swin block on a vector of
    scalar forcing terms (e.g. CO2, SST), via zero-initialised per-block adapters (AdaLN-Zero).
    Individual forcing terms can be ignored, either statically (`active_forcings`) or per call
    (`forcing_mask`). At construction, the adapters are exactly zero, so the model is
    bit-for-bit identical to a stock, unconditioned `Aurora` until the conditioning pathway is
    trained."""

    def __init__(
        self,
        *,
        surf_vars: tuple[str, ...] = ("2t", "10u", "10v", "msl"),
        static_vars: tuple[str, ...] = ("lsm", "z", "slt"),
        atmos_vars: tuple[str, ...] = ("z", "u", "v", "t", "q"),
        window_size: tuple[int, int, int] = (2, 6, 12),
        encoder_depths: tuple[int, ...] = (6, 10, 8),
        encoder_num_heads: tuple[int, ...] = (8, 16, 32),
        decoder_depths: tuple[int, ...] = (8, 10, 6),
        decoder_num_heads: tuple[int, ...] = (32, 16, 8),
        patch_size: int = 4,
        embed_dim: int = 512,
        num_heads: int = 16,
        timestep: timedelta = timedelta(hours=6),
        max_history_size: int = 2,
        use_lora: bool = True,
        forcing_hidden_dim: int = 128,
        adapter_bottleneck_dim: int = 32,
        forcing_names: tuple[str, ...] = ("co2",),
        forcing_mean: float | Sequence[float] = 0.0,
        forcing_scale: float | Sequence[float] = 1.0,
        active_forcings: Optional[tuple[str, ...]] = None,
        **aurora_kwargs,
    ) -> None:
        """Construct an instance of the model.

        Args:
            surf_vars (tuple[str, ...], optional): All surface-level variables supported by the
                model. Forwarded to `Aurora`.
            static_vars (tuple[str, ...], optional): All static variables supported by the model.
                Forwarded to `Aurora`.
            atmos_vars (tuple[str, ...], optional): All atmospheric variables supported by the
                model. Forwarded to `Aurora`.
            window_size (tuple[int, int, int], optional): Window size of the underlying Swin
                transformer. Forwarded to `Aurora`.
            encoder_depths (tuple[int, ...], optional): Number of blocks in each encoder layer.
                Forwarded to `Aurora`.
            encoder_num_heads (tuple[int, ...], optional): Number of attention heads in each
                encoder layer. Forwarded to `Aurora`.
            decoder_depths (tuple[int, ...], optional): Number of blocks in each decoder layer.
                Forwarded to `Aurora`.
            decoder_num_heads (tuple[int, ...], optional): Number of attention heads in each
                decoder layer. Forwarded to `Aurora`.
            patch_size (int, optional): Patch size. Forwarded to `Aurora`.
            embed_dim (int, optional): Patch embedding dimension. Forwarded to `Aurora`.
            num_heads (int, optional): Number of attention heads in the aggregation and
                deaggregation blocks. Forwarded to `Aurora`.
            timestep (timedelta, optional): Timestep of the model. Forwarded to `Aurora`.
            max_history_size (int, optional): Maximum number of history steps. Forwarded to
                `Aurora`.
            use_lora (bool, optional): Use LoRA adaptation in the wrapped `Aurora`. Forwarded to
                `Aurora`.
            forcing_hidden_dim (int, optional): Hidden dimension of the forcing encoder. Defaults
                to `128`.
            adapter_bottleneck_dim (int, optional): Width of the shared bottleneck between the
                forcing encoder and the per-block adapter heads. Keeps the helper network's
                parameter count near the ~5-10M target instead of the ~10x larger cost of
                per-block heads taking the full forcing embedding as input. Defaults to `32`.
            forcing_names (tuple[str, ...], optional): Names of the forcing terms, in the order
                they appear in the `forcing` tensor passed to `forward`. Defaults to `("co2",)`.
            forcing_mean (float | Sequence[float], optional): Forcing values are standardised as
                `(forcing - forcing_mean) / forcing_scale` before the forcing encoder. Raw values
                of order 100s (e.g. CO2 in ppm) make a single optimiser step overshoot, so set
                these to put each forcing near unit scale. A float applies to every forcing; a
                sequence gives one value per forcing. Defaults to `0.0` (no shift).
            forcing_scale (float | Sequence[float], optional): See `forcing_mean`. Defaults to
                `1.0` (no scaling).
            active_forcings (tuple[str, ...], optional): Subset of `forcing_names` the model
                uses. All other forcings are always ignored, whatever is passed to `forward`.
                Defaults to `None` (all forcings are active).
            **aurora_kwargs: Additional keyword arguments forwarded directly to `Aurora`, e.g.
                `mlp_ratio`, `drop_rate`, `stochastic`, `variable_lead_time`.
        """
        super().__init__()

        self.aurora = Aurora(
            surf_vars=surf_vars,
            static_vars=static_vars,
            atmos_vars=atmos_vars,
            window_size=window_size,
            encoder_depths=encoder_depths,
            encoder_num_heads=encoder_num_heads,
            decoder_depths=decoder_depths,
            decoder_num_heads=decoder_num_heads,
            patch_size=patch_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            timestep=timestep,
            max_history_size=max_history_size,
            use_lora=use_lora,
            **aurora_kwargs,
        )

        forcing_names = tuple(forcing_names)
        if not forcing_names or len(set(forcing_names)) != len(forcing_names):
            raise ValueError(f"forcing_names must be non-empty and unique, got {forcing_names}.")
        self.forcing_names = forcing_names
        self.num_forcings = len(forcing_names)

        self.forcing_mean = self._per_forcing("forcing_mean", forcing_mean)
        self.forcing_scale = self._per_forcing("forcing_scale", forcing_scale)
        if 0.0 in self.forcing_scale:
            raise ValueError(f"forcing_scale must be non-zero, got {self.forcing_scale}.")

        if active_forcings is None:
            active_forcings = forcing_names
        active_forcings = tuple(active_forcings)
        unknown = set(active_forcings) - set(forcing_names)
        if unknown:
            raise ValueError(f"active_forcings {sorted(unknown)} not in forcing_names {forcing_names}.")
        self.active_forcings = active_forcings

        # Non-persistent: these are rebuilt from the config, so checkpoints stay config-driven.
        self.register_buffer("_mean", torch.tensor(self.forcing_mean), persistent=False)
        self.register_buffer("_scale", torch.tensor(self.forcing_scale), persistent=False)
        self.register_buffer(
            "_active",
            torch.tensor([name in active_forcings for name in forcing_names]),
            persistent=False,
        )
        for p in self.aurora.parameters():
            p.requires_grad_(False)

        # Read at runtime: it depends on the backbone's actual encoder/decoder depths.
        self.adapter_dims = self.aurora.backbone.adapter_dims

        # Input is the masked, standardised forcings plus the mask itself, so the encoder can
        # tell an ignored forcing apart from one that happens to equal its mean.
        self.forcing_encoder = nn.Sequential(
            nn.Linear(2 * self.num_forcings, forcing_hidden_dim),
            nn.SiLU(),
            nn.Linear(forcing_hidden_dim, adapter_bottleneck_dim),
        )

        self.block_heads = nn.ModuleList(
            nn.Linear(adapter_bottleneck_dim, 6 * dim) for dim in self.adapter_dims
        )
        for head in self.block_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _per_forcing(self, name: str, value: float | Sequence[float]) -> tuple[float, ...]:
        """Broadcast a float, or validate a sequence, to one value per forcing."""
        if isinstance(value, (int, float)):
            return (float(value),) * self.num_forcings
        value = tuple(float(v) for v in value)
        if len(value) != self.num_forcings:
            raise ValueError(
                f"{name} has {len(value)} value(s) but there are {self.num_forcings} forcings."
            )
        return value

    def _as_batched(
        self, name: str, value: torch.Tensor | float, batch_size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Coerce a `(F,)` or `(batch, F)` input to `(batch, F)`."""
        value = torch.as_tensor(value, dtype=dtype, device=self._mean.device)
        if value.ndim == 0:
            value = value.reshape(1)
        if value.ndim not in (1, 2) or value.shape[-1] != self.num_forcings:
            raise ValueError(
                f"{name} must have shape ({self.num_forcings},) or (batch, {self.num_forcings}) "
                f"for forcings {self.forcing_names}, got {tuple(value.shape)}."
            )
        if value.ndim == 2 and value.shape[0] != batch_size:
            raise ValueError(f"{name} has batch size {value.shape[0]}, expected {batch_size}.")
        return value.expand(batch_size, -1)

    def forward(
        self,
        batch: Batch,
        forcing: torch.Tensor | float,
        forcing_mask: Optional[torch.Tensor] = None,
        lead_times: Optional[torch.Tensor] = None,
    ) -> Batch:
        """Run the forward pass.

        Args:
            batch (:class:`aurora.Batch`): Batch to run the model on.
            forcing (:class:`torch.Tensor` | float): Forcing terms, ordered as `forcing_names`,
                with shape `(F,)` (shared across the batch) or `(batch, F)`. A plain float or
                0-d tensor is accepted when there is a single forcing.
            forcing_mask (:class:`torch.Tensor`, optional): Boolean tensor of shape `(F,)` or
                `(batch, F)`; `False` ignores that forcing (e.g. because it is missing). Ignored
                forcings may hold any value, including NaN. Defaults to `None` (all present).
                Forcings not in `active_forcings` are ignored regardless.
            lead_times (:class:`torch.Tensor`, optional): Per-sample lead times of shape
                `(batch,)` in hours. Forwarded to `Aurora.forward`.

        Returns:
            :class:`aurora.Batch`: Prediction for the batch.

        Raises:
            ValueError: If a shape is wrong, or a forcing that is in use is not finite.
        """
        batch_size = next(iter(batch.surf_vars.values())).shape[0]
        ref = next(self.forcing_encoder.parameters())

        values = self._as_batched("forcing", forcing, batch_size, ref.dtype)
        if forcing_mask is None:
            mask = torch.ones_like(values, dtype=torch.bool)
        else:
            mask = self._as_batched("forcing_mask", forcing_mask, batch_size, torch.bool)
        mask = mask & self._active

        if not torch.isfinite(values[mask]).all():
            raise ValueError("Non-finite value in a forcing that is in use; mask it out instead.")

        # Neutralise ignored values before standardising so NaN/inf can never leak through.
        mean = self._mean.to(ref.dtype)
        standardised = (torch.where(mask, values, mean) - mean) / self._scale.to(ref.dtype)
        z = self.forcing_encoder(torch.cat([standardised, mask.to(ref.dtype)], dim=-1))

        adapters = []
        for dim, head in zip(self.adapter_dims, self.block_heads):
            scale_a, shift_a, gate_a, scale_m, shift_m, gate_m = head(z).split(dim, dim=-1)
            adapters.append(
                Swin3DBlockAdapter(
                    attention=Swin3DResidualAdapter(scale=scale_a, shift=shift_a, gate=gate_a),
                    mlp=Swin3DResidualAdapter(scale=scale_m, shift=shift_m, gate=gate_m),
                )
            )

        return self.aurora(batch, lead_times=lead_times, backbone_adapters=adapters)
