"""Head-only runs keep no pixel files (Bitcrush ISSUE-1941).

A head-only run trains on one pooled vector per image and reads the pixels
once, to make it. ``SmartCache.prepare(pixels=False)`` keeps the index (content
hash, mtime) and writes no ``.pt``. A pass that does need pixels (an incumbent
on another trunk) builds them in parallel, for the run only.

Everything here is CPU, with drawn images and the micro trunk; no training loop.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

import bittrainer.group_trainer as gt
import bittrainer.smart_cache as smart_cache_module
import bittrainer.trainer as bt
from bittrainer.dataset import ConceptDataset, build_bucket_batch_sampler
from bittrainer.gpu_augment import apply_val_transform
from bittrainer.group_dataset import GroupDataset
from bittrainer.model import backbone_feature_hash, pooled_features
from bittrainer.smart_cache import SmartCache
from bittrainer.tests.group_stub import CLASSES, group_config, make_group, micro_convnext

BUCKET = (64, 48)  # (w, h)


def _source(tmp_path: Path, name: str, seed: int) -> str:
    src = tmp_path / "src" / name
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(np.random.default_rng(seed).bytes(512))
    return os.path.normpath(str(src))


def _sample(path: str, **extra) -> dict:
    return {"path": path, "bucket": BUCKET, "label": 1, "split": "train", "concept_name": "c", **extra}


def _array(sample: dict) -> np.ndarray:
    return np.full((3, BUCKET[1], BUCKET[0]), 200 if sample.get("skin_normalise") else 50, np.uint8)


def _never_build(_sample: dict) -> np.ndarray:
    raise AssertionError("an index-only prepare must not build pixels")


def _cache(tmp_path: Path) -> SmartCache:
    return SmartCache(tmp_path / "cache", tqdm_enabled=False)


def _pt_files(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "cache").glob("*.pt"))


# ---------------------------------------------------------------------------
# SmartCache
# ---------------------------------------------------------------------------


def test_index_only_prepare_writes_no_pixel_file_and_keeps_the_hash(tmp_path):
    path = _source(tmp_path, "a.bin", 1)
    cache = _cache(tmp_path)

    cache.prepare([_sample(path)], _never_build, num_workers=1, pixels=False)

    assert _pt_files(tmp_path) == []
    assert cache.content_hash(path) == smart_cache_module._hash_file(path)
    assert cache.get(path) is None
    # A fresh process sees the same.
    reopened = _cache(tmp_path)
    assert reopened.content_hash(path) == cache.content_hash(path)
    assert reopened.get(path) is None


def test_second_index_only_run_does_not_read_the_source_again(tmp_path, monkeypatch):
    paths = [_source(tmp_path, f"{i}.bin", i) for i in range(3)]
    samples = [_sample(p) for p in paths]
    _cache(tmp_path).prepare(samples, _never_build, num_workers=1, pixels=False)

    hashed: list[str] = []
    real_hash = smart_cache_module._hash_file
    monkeypatch.setattr(
        smart_cache_module, "_hash_file", lambda p: (hashed.append(p), real_hash(p))[1]
    )
    # Other build settings (a crop run after a plain one) need no new hash either.
    again = [_sample(p, skin_normalise=True) for p in paths]
    cache = _cache(tmp_path)
    cache.prepare(again, _never_build, num_workers=1, pixels=False)

    assert hashed == []
    assert all(cache.content_hash(p) for p in paths)


def test_pixel_prepare_after_an_index_only_one_builds_the_files(tmp_path):
    paths = [_source(tmp_path, f"{i}.bin", i) for i in range(3)]
    samples = [_sample(p) for p in paths]
    _cache(tmp_path).prepare(samples, _never_build, num_workers=1, pixels=False)

    cache = _cache(tmp_path)
    cache.prepare(samples, _array, num_workers=1)

    assert len(_pt_files(tmp_path)) == 3
    for p in paths:
        tensor, _meta = cache.get(p)
        assert int(tensor[0, 0, 0]) == 50


def test_index_only_prepare_keeps_pixels_an_earlier_run_built(tmp_path):
    path = _source(tmp_path, "a.bin", 1)
    _cache(tmp_path).prepare([_sample(path)], _array, num_workers=1)

    cache = _cache(tmp_path)
    cache.prepare([_sample(path)], _never_build, num_workers=1, pixels=False)

    tensor, _meta = cache.get(path)
    assert int(tensor[0, 0, 0]) == 50


def test_index_only_entry_never_reads_a_file_built_under_other_settings(tmp_path):
    # Same bytes under two paths; the plain run built pixels, the index-only
    # run wants another build of them. The file name is shared (hash + size).
    plain = _source(tmp_path, "plain.bin", 5)
    twin = _source(tmp_path, "twin.bin", 5)
    _cache(tmp_path).prepare([_sample(plain)], _array, num_workers=1)

    cache = _cache(tmp_path)
    cache.prepare([_sample(twin, skin_normalise=True)], _never_build, num_workers=1, pixels=False)

    assert cache.get(twin) is None
    assert int(cache.get(plain)[0][0, 0, 0]) == 50


def test_same_path_under_other_settings_drops_its_old_pixels(tmp_path):
    path = _source(tmp_path, "a.bin", 1)
    _cache(tmp_path).prepare([_sample(path)], _array, num_workers=1)

    cache = _cache(tmp_path)
    cache.prepare([_sample(path, skin_normalise=True)], _never_build, num_workers=1, pixels=False)

    assert cache.get(path) is None  # the file on disk is the plain build
    preview = SmartCache.gc_preview(tmp_path / "cache")
    assert preview["orphan_pt"] == 1
    assert SmartCache.gc_clean(tmp_path / "cache")["removed_pt"] == 1
    assert _pt_files(tmp_path) == []
    assert _cache(tmp_path).content_hash(path)


def test_sourceless_lists_only_entries_that_have_pixels(tmp_path):
    with_pixels = _source(tmp_path, "a.bin", 1)
    index_only = _source(tmp_path, "b.bin", 2)
    cache = _cache(tmp_path)
    cache.prepare([_sample(with_pixels)], _array, num_workers=1)
    cache.prepare([_sample(index_only)], _never_build, num_workers=1, pixels=False)

    assert [s["path"] for s in _cache(tmp_path).iter_sourceless()] == [with_pixels]


def test_transient_pixels_are_removed_and_the_index_kept(tmp_path):
    kept = _source(tmp_path, "kept.bin", 1)
    paths = [_source(tmp_path, f"{i}.bin", 10 + i) for i in range(3)]
    cache = _cache(tmp_path)
    cache.prepare([_sample(kept)], _array, num_workers=1)
    cache.prepare([_sample(p) for p in paths], _never_build, num_workers=1, pixels=False)

    cache.prepare([_sample(p) for p in paths], _array, num_workers=1, transient=True)
    assert len(_pt_files(tmp_path)) == 4
    assert cache.get(paths[0]) is not None

    assert cache.discard_transient() == 3
    assert len(_pt_files(tmp_path)) == 1
    reopened = _cache(tmp_path)
    assert all(reopened.get(p) is None for p in paths)
    assert all(reopened.content_hash(p) for p in paths)
    assert reopened.get(kept) is not None
    assert cache.discard_transient() == 0


# ---------------------------------------------------------------------------
# Datasets: a pixel pass over an index-only set
# ---------------------------------------------------------------------------


def _image(path: Path, seed: int, size: int = 48) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return path


def _concept_val(tmp_path: Path, **kwargs) -> ConceptDataset:
    folder = tmp_path / "concept"
    positives = [_image(folder / f"pos{i}.png", i) for i in range(4)]
    negatives = [_image(tmp_path / "elsewhere" / f"neg{i}.png", 50 + i) for i in range(4)]
    return ConceptDataset(
        folder,
        split="val",
        positive_paths=[str(p) for p in positives],
        negative_paths=[str(p) for p in negatives],
        train_resolution=64,
        **kwargs,
    )


def test_concept_pixel_pass_builds_the_whole_split_once_for_the_run(tmp_path):
    from bittrainer.cache_builders import build_image_tensor

    val = _concept_val(tmp_path)
    cache = _cache(tmp_path)
    cache.prepare(val.samples, _never_build, num_workers=1, pixels=False)
    val.set_cache(cache)
    assert _pt_files(tmp_path) == []

    tensor, _label, bucket = val[0]

    assert np.array_equal(tensor.numpy(), build_image_tensor(val.samples[0]))
    assert tuple(tensor.shape[-2:]) == (bucket[1], bucket[0])
    assert len(_pt_files(tmp_path)) == len({s["path"] for s in val.samples})
    assert cache.discard_transient() == len({s["path"] for s in val.samples})
    assert _pt_files(tmp_path) == []


def test_group_pixel_pass_builds_the_whole_split_once_for_the_run(tmp_path):
    group = make_group(tmp_path / "group", per_class=2, val_per_class=2)
    val = GroupDataset(group, CLASSES, split="val", train_resolution=64)
    cache = _cache(tmp_path)
    cache.prepare(val.samples, _never_build, num_workers=1, pixels=False)
    val.set_cache(cache)

    item = val[0]

    assert tuple(item[0].shape[-2:]) == (item[2][1], item[2][0])
    assert len(_pt_files(tmp_path)) == len(val.samples)
    cache.discard_transient()
    assert _pt_files(tmp_path) == []


# ---------------------------------------------------------------------------
# Head-only tasks
# ---------------------------------------------------------------------------


def _noop(_msg: dict) -> None:
    return None


def test_group_head_only_prepare_writes_no_pixel_files(tmp_path):
    from bittrainer.generic.tasks.head_only_task import HeadOnlyTask

    group = make_group(tmp_path / "group", per_class=2, val_per_class=2)
    config = group_config(
        group, tmp_path / "ckpt", use_cache=True, cache_dir=str(tmp_path / "cache"),
    )
    task = HeadOnlyTask(config)

    task.prepare_data(SimpleNamespace(cb=_noop, stop_event=None))

    assert _pt_files(tmp_path) == []
    assert all(task.smart_cache.content_hash(s["path"]) for s in task.val_ds.samples)


def test_group_full_run_prepare_still_caches_pixels(tmp_path):
    group = make_group(tmp_path / "group", per_class=2, val_per_class=2)
    config = group_config(
        group, tmp_path / "ckpt", use_cache=True, cache_dir=str(tmp_path / "cache"),
    )

    train_ds, val_ds, _cache_obj, _buckets = gt._prepare_datasets_and_cache(
        config, cb=_noop, stop_event=None
    )

    assert len(_pt_files(tmp_path)) == len(train_ds.samples) + len(val_ds.samples)


def _concept_config(tmp_path: Path, **overrides) -> bt.TrainConfig:
    root = tmp_path / "concept"
    paths: dict[str, list[str]] = {}
    seed = 0
    for key, count in (("tp", 3), ("tn", 9), ("vp", 2), ("vn", 6)):
        paths[key] = []
        for index in range(count):
            seed += 1
            paths[key].append(str(_image(root / key / f"{index}.png", seed)))
    base = dict(
        concept_folder=str(root),
        checkpoint_dir=str(tmp_path / "ckpt"),
        cache_dir=str(tmp_path / "cache"),
        embedding_cache_dir=str(tmp_path / "embeddings"),
        training_mode="head_only",
        device="cpu",
        dtype="float32",
        use_cache=True,
        train_resolution=64,
        train_positive_paths=paths["tp"],
        train_negative_paths=paths["tn"],
        val_positive_paths=paths["vp"],
        val_negative_paths=paths["vn"],
    )
    base.update(overrides)
    return bt.TrainConfig(**base)


def test_binary_head_only_prepare_writes_no_pixel_files(tmp_path):
    from bittrainer.generic.tasks.binary_head_only_task import BinaryHeadOnlyTask

    task = BinaryHeadOnlyTask(_concept_config(tmp_path))

    task.prepare_data(SimpleNamespace(cb=_noop, stop_event=None))

    assert _pt_files(tmp_path) == []
    assert all(task.smart_cache.content_hash(s["path"]) for s in task.val_ds.samples)


def test_binary_full_run_prepare_still_caches_pixels(tmp_path):
    from bittrainer.generic.tasks.binary_task import BinaryTask

    task = BinaryTask(_concept_config(tmp_path, training_mode="full"))

    task.prepare_data(SimpleNamespace(cb=_noop, stop_event=None))

    assert len(_pt_files(tmp_path)) == len(
        {s["path"] for s in task.train_ds.samples + task.val_ds.samples}
    )


# ---------------------------------------------------------------------------
# Binary validation on the stored vectors
# ---------------------------------------------------------------------------


def _val_pass_fixture(tmp_path: Path):
    torch.manual_seed(0)
    model = micro_convnext(num_classes=2).eval()
    val = _concept_val(tmp_path)
    loader = DataLoader(
        val,
        batch_sampler=build_bucket_batch_sampler(val, batch_size=3),
        collate_fn=bt._collate_bucket_batch,
        num_workers=0,
    )
    with torch.no_grad():
        features = torch.stack([
            pooled_features(
                model, apply_val_transform(val[i][0].unsqueeze(0), dtype=torch.float32)
            )[0]
            for i in range(len(val))
        ])
    return model, val, loader, features, nn.CrossEntropyLoss(label_smoothing=0.1)


def test_binary_val_pass_on_stored_vectors_matches_the_image_pass(tmp_path):
    from bittrainer.generic.tasks.binary_head_only_task import evaluate_binary_cached

    model, _val, loader, features, criterion = _val_pass_fixture(tmp_path)
    cpu = torch.device("cpu")

    random.seed(3)
    live = bt.evaluate(model, loader, criterion, cpu, torch.float32)
    random.seed(3)
    cached = evaluate_binary_cached(model, features, loader, criterion, cpu, torch.float32)

    assert cached["labels"] == live["labels"]
    assert cached["kinds"] == live["kinds"] and cached["kinds"] is not None
    assert cached["probs"] == pytest.approx(live["probs"], abs=1e-5)
    assert cached["val_loss"] == pytest.approx(live["val_loss"], abs=1e-5)


def test_binary_task_scores_its_own_trunk_without_reading_an_image(tmp_path, monkeypatch):
    from bittrainer.generic.tasks.binary_head_only_task import BinaryHeadOnlyTask

    model, val, loader, features, criterion = _val_pass_fixture(tmp_path)
    task = BinaryHeadOnlyTask(_concept_config(tmp_path))
    task.val_ds = val
    task._val_loader = loader
    task._val_features = features
    task.criterion = criterion
    task.backbone_hash = backbone_feature_hash(model)
    ctx = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)

    reads: list[int] = []
    real_getitem = ConceptDataset.__getitem__
    monkeypatch.setattr(
        ConceptDataset, "__getitem__", lambda self, i: (reads.append(i), real_getitem(self, i))[1]
    )

    same_trunk = task._val_pass(ctx, model)
    assert reads == []
    assert len(same_trunk["probs"]) == len(val)

    torch.manual_seed(1)
    other = micro_convnext(num_classes=2).eval()
    other_trunk = task._val_pass(ctx, other)
    assert set(reads) == set(range(len(val)))
    assert len(other_trunk["probs"]) == len(val)


def test_binary_compare_promote_scores_through_the_given_pass(tmp_path):
    model = nn.Linear(2, 2)
    candidate = tmp_path / "candidate.pt"
    torch.save({"state_dict": model.state_dict()}, candidate)
    seen: list[nn.Module] = []

    def _pass(scored: nn.Module) -> dict:
        seen.append(scored)
        return {"val_loss": 0.1, "probs": [0.9, 0.2, 0.8, 0.1], "labels": [1, 0, 1, 0], "kinds": None}

    result = bt._binary_compare_promote(
        SimpleNamespace(auto_promote=False, model_size="atto"),
        best_checkpoint_path=str(candidate),
        existing_best=tmp_path / "best.pt",
        model=model,
        val_loader=None,
        criterion=None,
        device=torch.device("cpu"),
        dtype=torch.float32,
        best_val_f1=1.0,
        best_metrics={"f1": 1.0},
        best_epoch=0,
        epochs_completed=1,
        num_positives=2,
        train_ds=SimpleNamespace(_all_negative_paths=[]),
        evaluate_fn=_pass,
    )

    assert seen == [model]
    assert result["checkpoint_path"] == str(tmp_path / "best.pt")
    assert 0.0 < result["optimal_threshold"] < 1.0


# ---------------------------------------------------------------------------
# A whole binary head-only run, on the micro trunk
# ---------------------------------------------------------------------------


def _micro_binary(**kwargs) -> nn.Module:
    return micro_convnext(**{**kwargs, "num_classes": 2})


def _other_micro_binary(**kwargs) -> nn.Module:
    model = _micro_binary(**kwargs)
    with torch.no_grad():
        for parameter in model.stem.parameters():
            parameter.add_(0.5)
    return model


def test_binary_head_only_runs_keep_no_pixel_files(tmp_path, monkeypatch):
    import bittrainer.model as model_module

    for module in (bt, model_module):
        monkeypatch.setattr(module, "create_model", _micro_binary)
    reads: list[int] = []
    real_getitem = ConceptDataset.__getitem__
    monkeypatch.setattr(
        ConceptDataset, "__getitem__", lambda self, i: (reads.append(i), real_getitem(self, i))[1]
    )
    config = _concept_config(
        tmp_path,
        model_size="atto",
        from_scratch=False,
        max_epochs=4,
        patience=2,
        dataloader_workers=0,
        backbone_init={"source": "random_init", "checkpoint_path": None},
    )

    first = bt.run_training(config)
    assert first["mode"] == "head_only" and first["embedding_cache_stats"]["built"] > 0
    assert _pt_files(tmp_path) == [] and reads == []

    # An incumbent on the same trunk is scored on the stored vectors too.
    second = bt.run_training(config)
    assert second["embedding_cache_stats"]["built"] == 0
    assert _pt_files(tmp_path) == [] and reads == []

    # A new trunk: the incumbent's pass reads the images, from pixels built
    # for this run and removed when it ends.
    for module in (bt, model_module):
        monkeypatch.setattr(module, "create_model", _other_micro_binary)
    config.from_scratch = True
    third = bt.run_training(config)
    assert third["mode"] == "head_only"
    assert reads
    assert _pt_files(tmp_path) == []
