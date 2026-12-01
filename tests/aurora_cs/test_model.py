"""Tests for `AuroraCS`: zero-init identity, forcing conditioning, and forcing masking.

Zero-init identity check for `AuroraCS`.

At construction, every per-block adapter head is zero-initialised, so the adapters
`AuroraCS.forward` builds are all-zero `Swin3DBlockAdapter`s. Per the upstream fork's own
tests, all-zero adapters are bit-for-bit equivalent to omitting `backbone_adapters` entirely.
This test checks that invariant holds through the `AuroraCS` wrapper, regardless of the
forcing value.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from aurora import Batch, Metadata

from aurora_cs import load_checkpoint, save_checkpoint
from aurora_cs.model import AuroraCS
from components.train_aurora_cs.train_aurora_cs import MODEL_CONFIG

TINY = dict(
    encoder_depths=(2, 2),
    encoder_num_heads=(2, 2),
    decoder_depths=(2, 2),
    decoder_num_heads=(2, 2),
    embed_dim=32,
    num_heads=2,
    patch_size=4,
    max_history_size=1,
    use_lora=False,
)


@pytest.fixture
def tiny_batch() -> Batch:
    torch.manual_seed(0)
    h = w = 16
    b, t, c = 1, 1, 3
    lat = torch.linspace(90, -90, h)
    lon = torch.linspace(0, 360, w + 1)[:-1]
    return Batch(
        surf_vars={name: torch.randn(b, t, h, w) for name in ("2t", "10u", "10v", "msl")},
        static_vars={name: torch.randn(h, w) for name in ("lsm", "z", "slt")},
        atmos_vars={name: torch.randn(b, t, c, h, w) for name in ("z", "u", "v", "t", "q")},
        metadata=Metadata(
            lat=lat,
            lon=lon,
            time=(datetime(2020, 1, 1),),
            atmos_levels=(1000, 500, 100),
        ),
    )


@pytest.fixture
def tiny_model() -> AuroraCS:
    torch.manual_seed(0)
    model = AuroraCS(
        encoder_depths=(2, 2),
        encoder_num_heads=(2, 2),
        decoder_depths=(2, 2),
        decoder_num_heads=(2, 2),
        embed_dim=32,
        num_heads=2,
        patch_size=4,
        max_history_size=1,
        use_lora=False,
    )
    # Aurora zero-inits each block's AdaLN modulation, which silences every block until trained;
    # randomise it so the tiny backbone behaves like a pretrained one and adapters can matter.
    with torch.no_grad():
        for name, param in model.aurora.named_parameters():
            if "ln_modulation" in name and param.dim() == 2:
                torch.nn.init.normal_(param, std=0.1)
    model.eval()
    return model


def _surf_atmos(pred: Batch) -> list[torch.Tensor]:
    return [*pred.surf_vars.values(), *pred.atmos_vars.values()]


def _max_abs_diff(a: Batch, b: Batch) -> float:
    return max((x - y).abs().max().item() for x, y in zip(_surf_atmos(a), _surf_atmos(b)))


def test_zero_init_adapters_are_a_no_op(tiny_model: AuroraCS, tiny_batch: Batch):
    """Verifies that an AuroraCS model with a no-op conditioning network behaves identically
    to the baseline Aurora."""

    with torch.no_grad():
        conditioned = tiny_model(tiny_batch, forcing=417.0)
        baseline = tiny_model.aurora(tiny_batch)

    for name in conditioned.surf_vars:
        assert torch.equal(conditioned.surf_vars[name], baseline.surf_vars[name])
    for name in conditioned.atmos_vars:
        assert torch.equal(conditioned.atmos_vars[name], baseline.atmos_vars[name])


def test_nonzero_adapters_change_outputs_and_depend_on_forcing(
    tiny_model: AuroraCS, tiny_batch: Batch
):
    """Non-zero adapters change the output, deterministically and as a function of the forcing."""
    for head in tiny_model.block_heads:
        torch.nn.init.normal_(head.weight, std=0.5)
        torch.nn.init.normal_(head.bias, std=0.5)

    with torch.no_grad():
        baseline = tiny_model.aurora(tiny_batch)
        low = tiny_model(tiny_batch, forcing=280.0)
        high = tiny_model(tiny_batch, forcing=560.0)
        high_again = tiny_model(tiny_batch, forcing=560.0)

    assert _max_abs_diff(low, baseline) > 1e-4, "conditioning had no effect on the output"
    assert _max_abs_diff(low, high) > 1e-4, "output does not depend on the forcing value"
    assert _max_abs_diff(high, high_again) == 0.0, "same forcing must give the same output"


def test_one_training_step_moves_only_the_conditioning_pathway(
    tiny_model: AuroraCS, tiny_batch: Batch
):
    """One optimiser step updates the conditioning pathway and leaves the frozen Aurora alone."""
    aurora_before = {k: v.clone() for k, v in tiny_model.aurora.state_dict().items()}
    with torch.no_grad():
        baseline = tiny_model.aurora(tiny_batch)

    trainable = [p for p in tiny_model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=1e-2)
    target = {k: v + 1.0 for k, v in baseline.surf_vars.items()}
    pred = tiny_model(tiny_batch, forcing=417.0)
    loss = sum(torch.nn.functional.mse_loss(pred.surf_vars[k], target[k]) for k in target)
    loss.backward()

    assert all(
        p.grad is None for p in tiny_model.aurora.parameters()
    ), "the base Aurora must stay frozen"
    assert any(head.weight.grad.abs().max() > 0 for head in tiny_model.block_heads)
    optimizer.step()

    for k, v in tiny_model.aurora.state_dict().items():
        assert torch.equal(v, aurora_before[k]), f"base Aurora weight {k} changed"
    with torch.no_grad():
        after = tiny_model(tiny_batch, forcing=417.0)
    assert _max_abs_diff(after, baseline) > 1e-6, "training did not change the model's output"


def _drift_after_one_adam_step(model, batch, forcing):
    with torch.no_grad():
        baseline = model.aurora(batch)
    target = {k: v + 0.1 for k, v in baseline.surf_vars.items()}
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    pred = model(batch, forcing=forcing)
    sum(torch.nn.functional.mse_loss(pred.surf_vars[k], target[k]) for k in target).backward()
    optimizer.step()
    with torch.no_grad():
        return _max_abs_diff(model(batch, forcing=forcing), baseline)


def test_standardising_forcing_tames_the_first_optimiser_step(tiny_batch):
    """Raw CO2 values (~400 ppm) must not make one optimiser step wreck the pretrained Aurora."""

    def build(**kwargs):
        torch.manual_seed(0)
        model = AuroraCS(**TINY, **kwargs)
        with torch.no_grad():
            for name, param in model.aurora.named_parameters():
                if "ln_modulation" in name and param.dim() == 2:
                    torch.nn.init.normal_(param, std=0.1)
        return model.eval()

    raw = _drift_after_one_adam_step(build(), tiny_batch, 400.0)
    scaled = _drift_after_one_adam_step(
        build(forcing_mean=350.0, forcing_scale=100.0), tiny_batch, 400.0
    )
    assert scaled < raw / 10


@pytest.mark.parametrize(
    ("name", "values"), [("co2", (350.0, 430.0, 1000.0)), ("sst", (286.0, 291.0, 296.0))]
)
def test_training_config_standardises_each_forcing_to_unit_scale(name, values):
    i = MODEL_CONFIG["forcing_names"].index(name)
    mean, scale = MODEL_CONFIG["forcing_mean"][i], MODEL_CONFIG["forcing_scale"][i]
    for value in values:
        assert abs((value - mean) / scale) < 10
    assert len(MODEL_CONFIG["forcing_mean"]) == len(MODEL_CONFIG["forcing_scale"]) == 2


def test_forcing_standardisation_survives_checkpoint_round_trip(tmp_path: Path, tiny_batch: Batch):
    """Single-forcing mean/scale survive a checkpoint round trip and give identical outputs."""
    config = dict(TINY, forcing_mean=350.0, forcing_scale=100.0)
    model = AuroraCS(**config)
    for head in model.block_heads:
        torch.nn.init.normal_(head.weight, std=0.5)
    save_checkpoint(model, config, tmp_path)
    loaded = load_checkpoint(tmp_path)
    assert (loaded.forcing_mean, loaded.forcing_scale) == ((350.0,), (100.0,))
    with torch.no_grad():
        assert _max_abs_diff(model.eval()(tiny_batch, forcing=420.0), loaded(tiny_batch, forcing=420.0)) == 0.0


def test_defaults_leave_existing_checkpoints_unchanged():
    """Default config is a single, unstandardised `co2` forcing."""
    model = AuroraCS(**TINY)
    assert (model.forcing_mean, model.forcing_scale) == ((0.0,), (1.0,))
    assert model.forcing_names == ("co2",)


TWO = {
    **TINY,
    "forcing_names": ("co2", "sst"),
    "forcing_mean": (350.0, 290.0),
    "forcing_scale": (100.0, 10.0),
}


def _randomised(model: AuroraCS) -> AuroraCS:
    """Make a tiny model whose conditioning pathway has a visible effect."""
    with torch.no_grad():
        for name, param in model.aurora.named_parameters():
            if "ln_modulation" in name and param.dim() == 2:
                torch.nn.init.normal_(param, std=0.1)
        for head in model.block_heads:
            torch.nn.init.normal_(head.weight, std=0.5)
            torch.nn.init.normal_(head.bias, std=0.5)
    return model.eval()


@pytest.fixture
def two_forcing_model() -> AuroraCS:
    """A tiny `AuroraCS` with `co2` and `sst` forcings and a non-trivial conditioning pathway."""
    torch.manual_seed(0)
    return _randomised(AuroraCS(**TWO))


def _run(model: AuroraCS, batch: Batch, *args: Any, **kwargs: Any) -> Batch:
    """Call `model` on `batch` without gradients."""
    with torch.no_grad():
        return model(batch, *args, **kwargs)


@pytest.mark.parametrize("mask", [None, [True, False], [False, False]])
def test_zero_init_is_a_no_op_for_multiple_forcings(tiny_batch: Batch, mask: Optional[list[bool]]):
    """Zero-initialised adapters match the plain Aurora whatever the forcing mask."""
    torch.manual_seed(0)
    model = AuroraCS(**TWO).eval()
    forcing = torch.tensor([417.0, 291.0])
    mask = None if mask is None else torch.tensor(mask)
    with torch.no_grad():
        baseline = model.aurora(tiny_batch)
    pred = _run(model, tiny_batch, forcing, forcing_mask=mask)
    assert _max_abs_diff(pred, baseline) == 0.0


def test_each_forcing_changes_the_output(two_forcing_model: AuroraCS, tiny_batch: Batch):
    """Changing either forcing on its own changes the prediction."""
    base = _run(two_forcing_model, tiny_batch, torch.tensor([400.0, 290.0]))
    co2 = _run(two_forcing_model, tiny_batch, torch.tensor([500.0, 290.0]))
    sst = _run(two_forcing_model, tiny_batch, torch.tensor([400.0, 295.0]))
    assert _max_abs_diff(base, co2) > 1e-4
    assert _max_abs_diff(base, sst) > 1e-4


def test_masked_forcing_has_no_effect_but_masking_does(
    two_forcing_model: AuroraCS, tiny_batch: Batch
):
    """A masked forcing's value (even NaN) is irrelevant, but masking differs from the mean."""
    mask = torch.tensor([True, False])
    a = _run(two_forcing_model, tiny_batch, torch.tensor([400.0, 290.0]), forcing_mask=mask)
    b = _run(two_forcing_model, tiny_batch, torch.tensor([400.0, -1e9]), forcing_mask=mask)
    nan = _run(two_forcing_model, tiny_batch, torch.tensor([400.0, float("nan")]), forcing_mask=mask)
    full = _run(two_forcing_model, tiny_batch, torch.tensor([400.0, 290.0]))
    assert _max_abs_diff(a, b) == 0.0
    assert _max_abs_diff(a, nan) == 0.0
    assert all(torch.isfinite(x).all() for x in _surf_atmos(nan))
    assert _max_abs_diff(a, full) > 1e-4, "an absent forcing must differ from one at its mean"


def test_static_active_forcings_match_a_per_call_mask(tiny_batch: Batch):
    """`active_forcings` equals masking per call, and cannot be re-enabled by a call's mask."""
    torch.manual_seed(0)
    full = _randomised(AuroraCS(**TWO))
    subset = AuroraCS(**TWO, active_forcings=("co2",))
    subset.load_state_dict(full.state_dict())
    forcing = torch.tensor([400.0, 295.0])
    expected = _run(full, tiny_batch, forcing, forcing_mask=torch.tensor([True, False]))
    assert _max_abs_diff(_run(subset, tiny_batch, forcing), expected) == 0.0
    # Cannot be re-enabled per call.
    override = _run(subset, tiny_batch, forcing, forcing_mask=torch.tensor([True, True]))
    assert _max_abs_diff(override, expected) == 0.0


def test_per_sample_forcing_and_mask(two_forcing_model: AuroraCS, tiny_batch: Batch):
    """A `(batch, F)` forcing and mask give each sample the same result as a single-sample call."""
    batch2 = Batch(
        surf_vars={k: v.repeat(2, 1, 1, 1) for k, v in tiny_batch.surf_vars.items()},
        static_vars=tiny_batch.static_vars,
        atmos_vars={k: v.repeat(2, 1, 1, 1, 1) for k, v in tiny_batch.atmos_vars.items()},
        metadata=Metadata(
            lat=tiny_batch.metadata.lat,
            lon=tiny_batch.metadata.lon,
            time=tiny_batch.metadata.time * 2,
            atmos_levels=tiny_batch.metadata.atmos_levels,
        ),
    )
    forcing = torch.tensor([[400.0, 290.0], [450.0, 300.0]])
    mask = torch.tensor([[True, True], [True, False]])
    pred = _run(two_forcing_model, batch2, forcing, forcing_mask=mask)
    for i in range(2):
        single = _run(two_forcing_model, tiny_batch, forcing[i], forcing_mask=mask[i])
        for a, b in zip(_surf_atmos(pred), _surf_atmos(single)):
            assert torch.allclose(a[i : i + 1], b, atol=1e-5)


def test_non_finite_forcing_in_use_raises(two_forcing_model: AuroraCS, tiny_batch: Batch):
    """A NaN in an unmasked forcing is rejected rather than silently propagated."""
    with pytest.raises(ValueError, match="Non-finite"):
        two_forcing_model(tiny_batch, torch.tensor([400.0, float("nan")]))


@pytest.mark.parametrize(
    "forcing, mask",
    [
        (torch.zeros(3), None),
        (torch.zeros(3, 2), None),
        (400.0, None),
        (torch.zeros(2), torch.ones(3, dtype=torch.bool)),
    ],
)
def test_bad_shapes_raise(
    two_forcing_model: AuroraCS,
    tiny_batch: Batch,
    forcing: torch.Tensor | float,
    mask: Optional[torch.Tensor],
):
    """Forcings or masks with the wrong shape raise a `ValueError`."""
    with pytest.raises(ValueError):
        two_forcing_model(tiny_batch, forcing, forcing_mask=mask)


def test_scalar_forcing_still_works_for_one_forcing(tiny_model: AuroraCS, tiny_batch: Batch):
    """With a single forcing, a float behaves like a one-element tensor."""
    a = _run(tiny_model, tiny_batch, 417.0)
    b = _run(tiny_model, tiny_batch, torch.tensor([417.0]))
    assert _max_abs_diff(a, b) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"forcing_names": ()},
        {"forcing_names": ("co2", "co2")},
        {"forcing_names": ("co2", "sst"), "forcing_mean": (0.0,)},
        {"forcing_names": ("co2", "sst"), "forcing_scale": (1.0, 0.0)},
        {"active_forcings": ("sst",)},
    ],
)
def test_invalid_forcing_config_raises(kwargs: dict[str, Any]):
    """Empty/duplicate names, mismatched mean/scale, zero scale and unknown actives are rejected."""
    with pytest.raises(ValueError):
        AuroraCS(**TINY, **kwargs)


def test_scalar_mean_and_scale_broadcast():
    """A float `forcing_mean`/`forcing_scale` is applied to every forcing."""
    model = AuroraCS(**TINY, forcing_names=("co2", "sst"), forcing_mean=1.0, forcing_scale=2.0)
    assert (model.forcing_mean, model.forcing_scale) == ((1.0, 1.0), (2.0, 2.0))


def test_multi_forcing_config_survives_checkpoint_round_trip(tmp_path: Path, tiny_batch: Batch):
    """Names, standardisation and active forcings survive a checkpoint round trip."""
    config = {**TWO, "active_forcings": ("co2", "sst")}
    model = _randomised(AuroraCS(**config))
    save_checkpoint(model, config, tmp_path)
    loaded = load_checkpoint(tmp_path).eval()
    assert loaded.forcing_names == ("co2", "sst")
    assert loaded.forcing_mean == (350.0, 290.0)
    forcing, mask = torch.tensor([420.0, 292.0]), torch.tensor([True, False])
    expected = _run(model, tiny_batch, forcing, forcing_mask=mask)
    assert _max_abs_diff(expected, _run(loaded, tiny_batch, forcing, forcing_mask=mask)) == 0.0
