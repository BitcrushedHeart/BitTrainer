"""Gradient accumulation in the backbone loop (Bitcrush ISSUE-1754).

On the home RTX 4090 a BitVision Large trunk trained at ~25 img/s at 384 px with the GPU
mostly idle: Prodigy_adv with Kourkoutas-beta launches thousands of tiny kernels per
optimizer step, a fixed cost per step however large the batch. ``effective_batch_size``
runs several batches through forward and backward before one optimizer step, so that cost
is paid once per that many images. Off (``None``) by default: the loop is unchanged.

Clipping happens once per optimizer step (``test_grad_clipping``), so counting clip calls
counts optimizer steps.
"""

from __future__ import annotations

import asyncio
import math

import bittrainer.backbone_trainer as bb
from bittrainer.tests.test_backbone_generic import _request
from bittrainer.tools import backbone_pack_train


def _steps(tmp_path, monkeypatch, **config) -> int:
    import bittrainer.generic.tasks.backbone_task as bt

    calls: list[float] = []
    monkeypatch.setattr(bt, "clip_gradients", lambda *_a, **_k: calls.append(1.0))
    request = _request(tmp_path, epochs=1, max_steps=None, n=16)
    request["training_config"].update(config)
    asyncio.run(bb.run_backbone_training(request))
    return len(calls)


def test_accumulation_steps_once_per_effective_batch_and_flushes_the_rest(
    tmp_path, monkeypatch
):
    plain = _steps(tmp_path / "plain", monkeypatch)
    # 8 images a step from batches of 4: two batches a step; an odd batch left
    # at the end of the epoch still makes a step rather than being lost.
    paired = _steps(tmp_path / "paired", monkeypatch, effective_batch_size=8)
    assert plain > 2
    assert paired == math.ceil(plain / 2)


def test_an_effective_batch_no_larger_than_the_batch_changes_nothing(
    tmp_path, monkeypatch
):
    plain = _steps(tmp_path / "plain", monkeypatch)
    assert _steps(tmp_path / "same", monkeypatch, effective_batch_size=4) == plain


def test_the_cli_takes_it_through_set():
    # ``--set effective_batch_size=160`` reaches the training config as a number.
    assert backbone_pack_train._setting("effective_batch_size=160") == (
        "effective_batch_size",
        160,
    )
