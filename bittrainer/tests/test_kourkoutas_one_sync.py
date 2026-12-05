"""Kourkoutas-beta asks the GPU for every layer's beta2 one at a time (Bitcrush ISSUE-1754).

On the home RTX 4090 a BitVision trunk trained at a quarter of the card's speed: the
optimizer's per-layer ``beta2.item()`` (and a second ``.item()`` per layer for its
statistics) stalled the CPU until the GPU drained, dozens of times a step. The batched
``prepare_step`` computes the same numbers and fetches them in one transfer. These tests
hold it to the library's own arithmetic, bit for bit.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from bittrainer.generic import kourkoutas_one_sync
from bittrainer.generic.optimizer import make_optimizer


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3), nn.GELU(), nn.Conv2d(8, 8, 3), nn.Flatten(), nn.Linear(8 * 4 * 4, 5)
    )


def _train(model: nn.Module, optimizer, steps: int = 60) -> None:
    gen = torch.Generator().manual_seed(1)
    for _ in range(steps):
        x = torch.randn(4, 3, 8, 8, generator=gen)
        y = torch.randint(0, 5, (4,), generator=gen)
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()


def test_the_batched_prepare_step_trains_bit_for_bit_like_the_library(monkeypatch):
    library_model = _model()
    patched_model = copy.deepcopy(library_model)
    monkeypatch.setattr(kourkoutas_one_sync, "ENABLED", False)
    library = make_optimizer(library_model)
    monkeypatch.setattr(kourkoutas_one_sync, "ENABLED", True)
    patched = make_optimizer(patched_model)
    assert patched.kourkoutas_helper.prepare_step.__func__ is kourkoutas_one_sync.prepare_step
    assert library.kourkoutas_helper.prepare_step.__func__ is not kourkoutas_one_sync.prepare_step

    _train(library_model, library)
    _train(patched_model, patched)

    for a, b in zip(library_model.parameters(), patched_model.parameters(), strict=True):
        assert torch.equal(a, b)
    lib_state = library.kourkoutas_helper.layer_state
    new_state = patched.kourkoutas_helper.layer_state
    assert lib_state.keys() == new_state.keys()
    for key in lib_state:
        assert lib_state[key]["dynamic_beta2"] == new_state[key]["dynamic_beta2"]
    assert library.kourkoutas_helper.last_beta2_stats == patched.kourkoutas_helper.last_beta2_stats


def test_one_transfer_per_step_not_one_per_layer(monkeypatch):
    model = _model()
    optimizer = make_optimizer(model)
    helper = optimizer.kourkoutas_helper
    calls = {"item": 0, "tolist": 0}
    real_item, real_tolist = torch.Tensor.item, torch.Tensor.tolist

    def _item(self):
        calls["item"] += 1
        return real_item(self)

    def _tolist(self):
        calls["tolist"] += 1
        return real_tolist(self)

    _train(model, optimizer, steps=2)  # build the layer state
    monkeypatch.setattr(torch.Tensor, "item", _item)
    monkeypatch.setattr(torch.Tensor, "tolist", _tolist)
    helper.prepare_step(10, torch.device("cpu"))

    assert len(helper.layer_info) > 2  # several layers: the old code paid one each
    assert calls == {"item": 0, "tolist": 1}
