"""Opt-in, fail-closed feature cache for thread0's TrajSlicerDataset/VWorldModel.

The cache is trusted local input, not a format for loading untrusted files.
See experiments/042_dino_feature_cache/README.md for the integration contract.
"""
import hashlib
import importlib.metadata
import inspect
import json
import pickle
import random
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json_hash(value):
    return _digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _tensor_hash(tensor):
    x = tensor.detach().cpu().contiguous()
    return _json_hash([str(x.dtype), list(x.shape), _digest(x.reshape(-1).view(torch.uint8).numpy().tobytes())])


def _source(obj):
    cls = obj if isinstance(obj, type) else type(obj)
    try:
        return _digest(inspect.getsource(cls).encode())
    except (OSError, TypeError):
        raise ValueError("Source unavailable for " + str(cls))


def _state_hash(module):
    return _json_hash({k: _tensor_hash(v) for k, v in module.state_dict().items()})


def _runtime(model):
    enc = model.encoder
    if model.train_encoder or any(p.requires_grad for p in enc.parameters()):
        raise ValueError("Cache requires a frozen encoder")
    if any(m.training for m in enc.modules()):
        raise ValueError("Cache requires every encoder module in eval mode")
    if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
        raise ValueError("Autocast is not supported")
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError("Enable torch deterministic algorithms before cache use")
    if torch.backends.cudnn.benchmark:
        raise ValueError("cudnn benchmark must be disabled")
    device = next(enc.parameters(), next(enc.buffers(), torch.empty(0))).device
    try:
        torchvision_version = importlib.metadata.version("torchvision")
    except importlib.metadata.PackageNotFoundError:
        torchvision_version = None
    return {
        "encoder_class": type(enc).__module__ + "." + type(enc).__qualname__,
        "encoder_source": _source(enc),
        "module_sources": {
            type(m).__module__ + "." + type(m).__qualname__: _source(m)
            for m in enc.modules()
        },
        "encoder_repr": repr(enc),
        "encoder_name": getattr(enc, "name", None),
        "feature_key": getattr(enc, "feature_key", None),
        "encoder_weights": _state_hash(enc),
        "encoder_transform": repr(model.encoder_transform),
        "encoder_transform_source": _source(model.encoder_transform),
        "torch": str(torch.__version__),
        "torchvision": torchvision_version,
        "device": str(device),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _base_index(dataset, index):
    # TrajSubset can be nested. Trajectory indices are relative to its underlying dataset.
    while hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        index = int(dataset.indices[index])
        dataset = dataset.dataset
    return dataset, int(index)


def _identities(slicer, index, split):
    traj, start, end = (int(x) for x in slicer.slices[index])
    _, base = _base_index(slicer.dataset, traj)
    return [(split, base, t) for t in range(start, end, int(slicer.frameskip))]


def _dataset_signature(slicer, split):
    if not hasattr(slicer, "slices") or not hasattr(slicer, "frameskip"):
        raise TypeError("Expected thread0 TrajSlicerDataset")
    # Include complete membership and ordered windows, not just a random seed.
    identities = [_identities(slicer, i, split) for i in range(len(slicer))]
    base, _ = _base_index(slicer.dataset, 0) if len(slicer.dataset) else (slicer.dataset, 0)
    tensor_fields = {k: _tensor_hash(v) for k, v in vars(base).items()
                     if isinstance(v, torch.Tensor)}
    return {
        "split": split,
        "windows_hash": _json_hash(identities),
        "window_count": len(identities),
        "frameskip": int(slicer.frameskip),
        "num_frames": int(slicer.num_frames),
        "slicer_source": _source(slicer),
        "dataset_class": type(base).__module__ + "." + type(base).__qualname__,
        "dataset_source": _source(base),
        "dataset_transform": repr(getattr(base, "transform", None)),
        "data_path": str(getattr(base, "data_path", "")),
        "dataset_tensor_fields": tensor_fields,
        "trajectory_lengths": [int(base.get_seq_length(i)) for i in range(len(base))],
    }


def _frame_key(identity):
    return _json_hash(list(identity))


def _encode(model, visual):
    b, t = visual.shape[:2]
    def rng_state():
        name, values, pos, has_gauss, cached = np.random.get_state()
        cuda = torch.cuda.get_rng_state(visual.device).numpy().tobytes() if visual.is_cuda else None
        return (random.getstate(), (name, values.tobytes(), pos, has_gauss, cached),
                torch.get_rng_state().numpy().tobytes(), cuda)
    before = _digest(pickle.dumps(rng_state()))
    with torch.no_grad():
        x = model.encoder_transform(visual.reshape(b * t, *visual.shape[2:]))
        z = model.encoder.forward(x)
    if before != _digest(pickle.dumps(rng_state())):
        raise ValueError("Encoder/transform consumed RNG state")
    if z.ndim != 3 or z.shape[0] != b * t:
        raise ValueError("Expected encoder output (B*T, patches, dim)")
    return z.reshape(b, t, *z.shape[1:])


def _save_new(path, obj):
    # Exclusive creation prevents accidentally overwriting another run's cache.
    with open(path, "xb") as f:
        torch.save(obj, f)


def build_cache(path, model, slicers):
    """Build from exact sliced datasets. Run on the same device/dtype as training.

    Features must be identical for repeated frames in the encountered windows;
    otherwise batch-dependent/stochastic encoders or transforms are rejected.
    A failed build leaves an incomplete directory which cannot be opened.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    (path / "frames").mkdir()
    runtime = _runtime(model)
    signatures = {s: _dataset_signature(d, s) for s, d in sorted(slicers.items())}
    if not signatures:
        raise ValueError("No splits")
    records, windows = {}, {}
    device = next(model.encoder.parameters(), next(model.encoder.buffers(), torch.empty(0))).device
    for split, dataset in sorted(slicers.items()):
        for i in range(len(dataset)):
            obs, act, state = dataset[i]
            ids = _identities(dataset, i, split)
            visual = obs["visual"]
            if len(ids) != len(visual):
                raise ValueError("Slice/frame count mismatch")
            # Re-read to reject random dataset transforms.
            obs2, act2, state2 = dataset[i]
            if not (torch.equal(visual, obs2["visual"]) and torch.equal(obs["proprio"], obs2["proprio"])
                    and torch.equal(act, act2) and torch.equal(state, state2)):
                raise ValueError("Non-deterministic dataset preprocessing")
            windows[split + ":" + str(i)] = {
                "proprio": _tensor_hash(obs["proprio"]), "action": _tensor_hash(act),
                "state": _tensor_hash(state),
            }
            v = visual.unsqueeze(0).to(device)
            features = _encode(model, v)
            if not torch.equal(features, _encode(model, v)):
                raise ValueError("Non-deterministic encoder or encoder transform")
            for j, identity in enumerate(ids):
                key = _frame_key(identity)
                frame_hash = _tensor_hash(visual[j])
                feat = features[0, j].detach().cpu().contiguous()
                record = {"identity": list(identity), "input_hash": frame_hash,
                          "feature_hash": _tensor_hash(feat), "dtype": str(feat.dtype),
                          "shape": list(feat.shape)}
                if key in records:
                    if records[key] != record:
                        raise ValueError("Frame features or preprocessing depend on window")
                else:
                    _save_new(path / "frames" / (key + ".pt"), feat)
                    records[key] = record
    if not records:
        raise ValueError("No frames")
    if runtime != _runtime(model):
        raise ValueError("Encoder changed while building cache")
    manifest = {"version": 1, "runtime": runtime, "datasets": signatures,
                "frames": records, "windows": windows}
    manifest["manifest_hash"] = _json_hash(manifest)
    # The manifest is written last; no incomplete cache can be opened.
    _save_new(path / "manifest.pt", manifest)


class CachedSlicer(Dataset):
    def __init__(self, dataset, split, cache):
        self.dataset, self.split, self.cache = dataset, split, cache
        if _dataset_signature(dataset, split) != cache.manifest["datasets"].get(split):
            raise ValueError("Dataset/split/windows mismatch")

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def __getitem__(self, index):
        obs, act, state = self.dataset[index]
        obs = dict(obs)
        expected = self.cache.manifest["windows"].get(self.split + ":" + str(index))
        if expected != {"proprio": _tensor_hash(obs["proprio"]), "action": _tensor_hash(act),
                        "state": _tensor_hash(state)}:
            raise ValueError("Window proprio/action/state mismatch")
        ids = _identities(self.dataset, index, self.split)
        feats = []
        for identity, image in zip(ids, obs["visual"]):
            feats.append(self.cache.read(identity, image))
        if len(feats) != len(obs["visual"]):
            raise ValueError("Slice/frame count mismatch")
        obs["_dino_cached"] = torch.stack(feats)
        return obs, act, state


class FeatureCache:
    def __init__(self, path, model):
        self.path = Path(path)
        self.manifest = torch.load(self.path / "manifest.pt", map_location="cpu", weights_only=True)
        checksum = self.manifest.pop("manifest_hash", None)
        if checksum != _json_hash(self.manifest):
            raise ValueError("Cache manifest hash mismatch")
        if self.manifest.get("version") != 1 or self.manifest["runtime"] != _runtime(model):
            raise ValueError("Cache encoder/runtime mismatch")
        self.verified_batches = set()

    def verify_integrity(self, model):
        """Full check, including silent .data writes; call at every epoch boundary."""
        if self.manifest["runtime"] != _runtime(model):
            raise ValueError("Cache encoder/runtime mismatch")

    def certify(self, model, loader):
        """Certify each exact batch before training, using the original encoder path."""
        self.verify_integrity(model)
        device = next(model.encoder.parameters(), next(model.encoder.buffers(), torch.empty(0))).device
        with torch.no_grad():
            for obs, _, _ in loader:
                visual = obs["visual"].to(device)
                feature = obs["_dino_cached"].to(device)
                actual = _encode(model, visual)
                if actual.dtype != feature.dtype or not torch.equal(actual, feature):
                    raise ValueError("Cached features differ from actual encoder for this batch")
                self.verified_batches.add((_tensor_hash(visual), _tensor_hash(feature)))
        self.verify_integrity(model)

    def read(self, identity, image):
        key = _frame_key(identity)
        record = self.manifest["frames"].get(key)
        if record is None or record["identity"] != list(identity) or record["input_hash"] != _tensor_hash(image):
            raise ValueError("Frame identity or preprocessed input mismatch")
        feature = torch.load(self.path / "frames" / (key + ".pt"), map_location="cpu", weights_only=True)
        if (str(feature.dtype) != record["dtype"] or list(feature.shape) != record["shape"]
                or _tensor_hash(feature) != record["feature_hash"]):
            raise ValueError("Corrupt cached feature")
        return feature

    def attach(self, model, *, prevalidated_only=False, fast_guard=False):
        """Replace only this instance's encode_obs; observations without cache use original.

        Calling model.train() normally makes even a frozen thread0 encoder train.
        No mode is changed here: caller must explicitly put the encoder in eval mode
        after each model.train() call, otherwise cached batches raise.
        """
        if hasattr(model, "_dino_cache_attached"):
            raise ValueError("Cache already attached")
        self.verify_integrity(model)
        if fast_guard and not prevalidated_only:
            raise ValueError("Fast guard requires prevalidated batches")
        original = model.encode_obs
        cache = self
        # Tensor versions catch normal in-place changes without copying/hashing the
        # whole encoder each batch. .data/storage writes bypass these counters.
        def cheap_signature(this):
            enc = this.encoder
            tensors = list(enc.named_parameters()) + list(enc.named_buffers())
            return (
                id(enc), bool(this.train_encoder),
                tuple((name, id(m), type(m), m.training) for name, m in enc.named_modules()),
                tuple((name, id(t), t._version, str(t.dtype), str(t.device), t.requires_grad)
                      for name, t in tensors),
                id(this.encoder_transform), repr(this.encoder_transform),
                getattr(enc, "name", None), getattr(enc, "feature_key", None),
                torch.is_autocast_enabled(), torch.is_autocast_cpu_enabled(),
                torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark,
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.get_float32_matmul_precision(),
            )
        initial_signature = cheap_signature(model)

        def encode_obs(this, obs):
            if "_dino_cached" not in obs:
                return original(obs)  # rollout/evaluation without dataset identity
            if fast_guard:
                if cheap_signature(this) != initial_signature:
                    raise ValueError("Cache encoder/runtime changed")
            else:
                cache.verify_integrity(this)
            visual, feature = obs["visual"], obs["_dino_cached"]
            if visual.requires_grad:
                raise ValueError("Input gradients are not supported")
            if feature.device != visual.device or feature.shape[:2] != visual.shape[:2]:
                raise ValueError("Cache batch device/shape mismatch")
            # Verify each distinct batch against the exact original encoder path once
            # per process. This catches batch-size/order-dependent numerical differences.
            batch_key = (_tensor_hash(visual), _tensor_hash(feature))
            if batch_key not in cache.verified_batches:
                if prevalidated_only:
                    raise ValueError("Batch not prevalidated; sample-wise shuffle changes batches")
                actual = _encode(this, visual)
                if actual.dtype != feature.dtype or not torch.equal(actual, feature):
                    raise ValueError("Cached features differ from actual encoder for this batch")
                cache.verified_batches.add(batch_key)
            return {"visual": feature, "proprio": this.encode_proprio(obs["proprio"])}

        model.encode_obs = types.MethodType(encode_obs, model)
        model._dino_cache_attached = True


class FixedBatchSampler(Sampler):
    """Keep batch membership fixed; optionally shuffle batch order only."""
    def __init__(self, size, batch_size, shuffle=False, seed=0):
        if batch_size <= 0:
            raise ValueError("Invalid batch size")
        self.batches = [list(range(i, min(i + batch_size, size)))
                        for i in range(0, size, batch_size)]
        self.shuffle = shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        order = (torch.randperm(len(self.batches), generator=self.generator).tolist()
                 if self.shuffle else range(len(self.batches)))
        for i in order:
            yield self.batches[i]


def install_trainer_cache(trainer, path, *, shuffle_batch_groups=False, seed=0, allow_multiprocess=False):
    """Opt-in thread0 Trainer integration, after Trainer.__init__, single process.

    Certifies all fixed batches once, before training. The default preserves
    thread0's shuffle=False order. Optional shuffling permutes whole batches,
    NOT individual samples. The encoder must remain immutable throughout each
    epoch: .data/storage writes bypass fast version checks. Full hashes are
    checked on entry to train()/val() once per epoch, and at certification.
    """
    if trainer.accelerator.num_processes != 1 and not allow_multiprocess:
        raise ValueError("Only single-process integration is supported (allow_multiprocess=True: lehami/dinowm_train.py, "
                         "cache built before, every process certifies its own batches)")
    model = trainer.model
    model.encoder.eval()
    cache = FeatureCache(path, model)
    wrapped = {s: CachedSlicer(trainer.datasets[s], s, cache) for s in ("train", "valid")}
    batch_size = trainer.cfg.gpu_batch_size
    workers = trainer.cfg.env.num_workers
    # Certify in the same fixed grouping that will be used in both phases.
    for split in wrapped:
        loader = DataLoader(wrapped[split], batch_size=batch_size, shuffle=False,
                            num_workers=workers)
        cache.certify(model, loader)
    loaders = {
        s: DataLoader(wrapped[s], batch_sampler=FixedBatchSampler(
            len(wrapped[s]), batch_size, shuffle=(shuffle_batch_groups and s == "train"), seed=seed),
            num_workers=workers)
        for s in wrapped
    }
    cache.attach(model, prevalidated_only=True, fast_guard=True)
    original_train = model.train

    def train_eval_encoder(this, mode=True):
        original_train(mode)
        this.encoder.eval()
        return this

    model.train = types.MethodType(train_eval_encoder, model)
    trainer.dataloaders["train"], trainer.dataloaders["valid"] = trainer.accelerator.prepare(
        loaders["train"], loaders["valid"])
    # Trainer.train/val are called once per epoch; model.train() is called each
    # batch, so placing the full fingerprint there would defeat the fast path.
    for name in ("train", "val"):
        if hasattr(trainer, name):
            original_phase = getattr(trainer, name)
            def phase(*args, _phase=original_phase, **kwargs):
                cache.verify_integrity(model)
                result = _phase(*args, **kwargs)
                cache.verify_integrity(model)
                return result
            setattr(trainer, name, phase)
    return cache
