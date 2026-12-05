"""Kourkoutas-beta's per-step beta2, fetched from the GPU once instead of once per layer.

adv_optm's ``KourkoutasHelper.prepare_step`` calls ``beta2.item()`` for every layer (layers
are bucketed by tensor shape: dozens in a ConvNeXt with its heads) and ``.mean().item()``
again for its statistics. Each ``.item()`` blocks the CPU until the GPU has drained, so on
a fast card the step became a string of stalls: a BitVision Large trunk on the home RTX
4090 trained at about a quarter of the card's speed, the GPU idle 90% of the time
(Bitcrush ISSUE-1754).

:func:`prepare_step` is the library's arithmetic, line for line, with the per-layer beta2
values gathered into one tensor and read back with a single ``tolist()``. The numbers are
the same floats (``item()`` and ``tolist()`` both read the float32 values), so training is
bit-identical (``test_kourkoutas_one_sync``). It is applied only to a helper that has the
structure this was written against; anything else keeps the library's own method.
"""

from __future__ import annotations

import types

import torch

#: Off only for the equivalence test, which trains the library's own method beside it.
ENABLED = True

_EXPECTED = (
    "layer_info",
    "layer_state",
    "_get_or_init_layer_ema_tensor",
    "last_beta2_stats",
)


def prepare_step(self, current_step: int, device) -> None:
    """Calculates dynamic beta2 for all layers using the completed accumulators from the
    PREVIOUS step (adv_optm's ``KourkoutasHelper.prepare_step``, one GPU read per step)."""
    master_defaults = self.optimizer.defaults
    layers: list[tuple[object, bool]] = []
    beta2s: list = []

    for layer_key, info in self.layer_info.items():
        group = info["group_ref"]
        if not group.get("kourkoutas_beta", False) and not group.get(
            "adam_kourkoutas_beta", False
        ):
            continue
        r_ema_tensor = self._get_or_init_layer_ema_tensor(
            layer_key, info["params"], device
        )
        accumulator = self.layer_state[layer_key]["sum_sq_accumulator"]
        pooled_grad_norm = torch.sqrt(accumulator)

        prefix = "adam_" if group.get("adam_kourkoutas_beta", False) else ""
        ema_alpha = group.get(
            f"{prefix}ema_alpha", master_defaults[f"{prefix}ema_alpha"]
        )
        betas_tuple = group.get(f"{prefix}betas", master_defaults[f"{prefix}betas"])
        beta2_max = betas_tuple[1]
        beta2_min = group.get(
            f"{prefix}beta2_min", master_defaults[f"{prefix}beta2_min"]
        )
        tiny_spike = group.get(
            f"{prefix}tiny_spike", master_defaults[f"{prefix}tiny_spike"]
        )
        k_warmup_steps = group.get(
            f"{prefix}k_warmup_steps", master_defaults[f"{prefix}k_warmup_steps"]
        )

        r_ema_tensor.mul_(ema_alpha).add_(pooled_grad_norm, alpha=1.0 - ema_alpha)
        raw = pooled_grad_norm / (r_ema_tensor + tiny_spike)
        sun = raw / (1.0 + raw)
        beta2_target = beta2_max - (beta2_max - beta2_min) * sun
        weight = min(1.0, current_step / k_warmup_steps) if k_warmup_steps > 0 else 1.0
        beta2 = (1.0 - weight) * beta2_max + weight * beta2_target

        as_float = (
            isinstance(beta2, torch.Tensor)
            and beta2.numel() == 1
            and not group.get("compiled_optimizer", False)
        )
        layers.append((layer_key, as_float))
        beta2s.append(beta2)
        # The library zeroes after reading beta2; beta2 is a new tensor, and work on
        # one stream runs in order, so zeroing now cannot change it.
        accumulator.zero_()

    scalars = [
        b.reshape(())
        for (_, as_float), b in zip(layers, beta2s, strict=True)
        if as_float
    ]
    values = iter(torch.stack(scalars).tolist() if scalars else [])
    beta2_log = []
    for (layer_key, as_float), beta2 in zip(layers, beta2s, strict=True):
        final = next(values) if as_float else beta2
        self.layer_state[layer_key]["dynamic_beta2"] = final
        beta2_log.append(final)

    if beta2_log:
        means = [
            b.mean().item() if isinstance(b, torch.Tensor) else float(b)
            for b in beta2_log
        ]
        self.last_beta2_stats = {"mean": sum(means) / len(means)}


def apply(optimizer) -> None:
    """Give *optimizer*'s Kourkoutas helper the one-read :func:`prepare_step`."""
    helper = getattr(optimizer, "kourkoutas_helper", None)
    if (
        not ENABLED
        or helper is None
        or not all(hasattr(helper, name) for name in _EXPECTED)
    ):
        return
    helper.prepare_step = types.MethodType(prepare_step, helper)
