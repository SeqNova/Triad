"""Paths and run metadata shared by the Triad entry points."""

import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TRIAD_DATA_ROOT", ROOT / "data")).expanduser().resolve()
FEATURES = (
    Path(os.environ.get("TRIAD_FEATURE_ROOT", ROOT / "features" / "triad")).expanduser().resolve()
)
OUTPUT = Path(os.environ.get("TRIAD_OUTPUT_ROOT", ROOT / "outputs" / "triad")).expanduser().resolve()
PROTOCOLS = ("random", "cold-protein", "cold-drug")
PARTS = ("train", "valid", "test")


def parse_device(text):
    """Normalise a CPU or CUDA request without initialising CUDA."""
    import argparse

    if text == "cpu":
        return text
    if text == "cuda":
        return "cuda:0"
    if re.fullmatch(r"cuda:(0|[1-9][0-9]{0,8})", text):
        return text
    raise argparse.ArgumentTypeError("Choose cpu, cuda or cuda:N with a nonnegative GPU index.")


def resolve_device(request, cuda):
    """Only automatic selection may choose CPU when CUDA is unavailable."""
    if request == "cpu":
        return "cpu"
    available = cuda.is_available()
    if request == "auto":
        if not available:
            return "cpu"
        request = "cuda:0"
    if not available:
        raise ValueError(
            f"{request} requested but CUDA is unavailable. Check the NVIDIA driver, "
            "CUDA_VISIBLE_DEVICES and the CUDA build of PyTorch, or use --device cpu."
        )
    index = int(request.split(":")[1])
    count = cuda.device_count()
    if index >= count:
        raise ValueError(f"{request} requested but PyTorch sees {count} CUDA device(s). "
                         "Choose a visible index starting at zero.")
    return request


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def split_path(dataset, protocol, fold):
    return DATA / "splits" / dataset / protocol / f"fold{fold}"


def add_options(parser):
    parser.add_argument(
        "--fold-ids",
        default=os.getenv("TRIAD_FOLDS"),
        help="Comma-separated fold IDs from 0 to 4, overriding --folds",
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="Training seed, set once before the fold loop"
    )
    parser.add_argument(
        "--dump-dir",
        default=os.getenv("TRIAD_DUMP_DIR"),
        help="Write best-validation test labels and scores to this directory",
    )


def check_args(parser, args):
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be a nonnegative 32-bit integer")
    if not 1 <= args.folds <= 5 or min(args.epoch, args.patience, args.batch) < 1:
        parser.error("Use 1 to 5 folds and positive epoch, patience and batch values")
    for name in (args.dataset, args.output_file):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            parser.error("Use dataset and run names without directory separators")
    if args.fold_ids is None:
        args.fold_ids = list(range(args.folds))
    else:
        if not re.fullmatch(r"[0-4](,[0-4])*", args.fold_ids):
            parser.error("Use e.g. --fold-ids 0,2")
        args.fold_ids = [int(item) for item in args.fold_ids.split(",")]
        if len(set(args.fold_ids)) != len(args.fold_ids):
            parser.error("Repeated folds are not supported")
    for fold in args.fold_ids:
        for part in PARTS:
            manifest = split_path(args.dataset, args.type, fold) / part / "samples.csv"
            if not manifest.is_file():
                parser.error(f"Missing {manifest}")


def check_features(parser, dataset):
    """Verify recorded input hashes before loading features."""
    import warnings

    cache = FEATURES / dataset
    index = DATA / "splits" / dataset
    manifest = cache / "extraction.json"
    try:
        meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read {manifest}: {exc}")
    if not isinstance(meta, dict) or not isinstance(meta.get("cache_files", {}), dict):
        parser.error(f"Invalid feature metadata in {manifest}")
    strict = "cache_files" in meta
    if (strict or "dataset" in meta) and meta.get("dataset") != dataset:
        parser.error(f"Expected dataset {dataset} in {manifest}")

    expected = {
        index / "smiles.csv": meta.get("smiles_sha256"),
        index / "protein.csv": meta.get("protein_sha256"),
    }
    for name in ("proteinsembeddings-base.npy", "drugtokens.npy"):
        record = meta.get("cache_files", {}).get(name, {})
        if not isinstance(record, dict):
            parser.error(f"Invalid entry for {name} in {manifest}")
        expected[cache / name] = record.get("sha256")

    for path, digest in expected.items():
        if digest is None and not strict:
            continue
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            parser.error(f"Missing or invalid hash for {path.name} in {manifest}")
        if not path.is_file():
            parser.error(f"Missing input listed in {manifest}: {path}")
        if file_hash(path) != digest:
            parser.error(f"SHA-256 mismatch for {path}. Restore matching inputs or use a fresh "
                         "TRIAD_FEATURE_ROOT.")
    if not strict or meta.get("unverified_existing_cache"):
        warnings.warn(
            f"Unverified cache provenance in {cache}. Verify the source and entity order "
            "manually before using these features.",
            RuntimeWarning,
        )


def score_path(args, fold, tag=None):
    name = tag or args.output_file
    return Path(args.dump_dir) / f"{name}_fold{fold}.npz"


def check_outputs(parser, paths):
    """Reject collisions across all requested folds before loading features."""
    planned = set()
    for path in map(Path, paths):
        if path.is_symlink() or path.exists():
            parser.error(f"Output already exists: {path}. Choose a new run tag or output path.")
        destination = path.resolve()
        if destination in planned:
            parser.error(f"Two outputs would use the same file: {path}")
        planned.add(destination)
    for path in planned:
        for parent in path.parents:
            if parent in planned or (parent.exists() and not parent.is_dir()):
                parser.error(f"Output directory would conflict with a file: {parent}")


class TrainingOutputs:
    def __init__(self, parser, args):
        tag = args.output_file
        root = OUTPUT / args.dataset
        results = root / "newresult" / tag
        models = root / "newmodel" / tag
        self.summary = results / "final" / (tag + "_avg.json")
        self.checkpoints = {i: models / f"fold{i}" / (tag + ".pt") for i in args.fold_ids}
        paths = [self.summary]
        if args.save_best:
            paths.extend(self.checkpoints.values())
        if args.dump_dir:
            paths.extend(score_path(args, fold) for fold in args.fold_ids)
        check_outputs(parser, paths)


def save_checkpoint(model, path, *, first=True):
    """Only a later validation improvement may replace this run's own checkpoint."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb" if first else "wb") as handle:
        torch.save(model.state_dict(), handle)


def dump_scores(args, fold, y, scores, tag=None):
    if not args.dump_dir:
        return
    import numpy as np

    if len(y) != len(scores):
        raise ValueError("Test labels and scores must have equal lengths")
    target = score_path(args, fold, tag)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        np.savez(handle, y_true=np.asarray(y), y_score=np.asarray(scores))


def write_json(file, payload, args):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x", encoding="utf-8") as f:
        json.dump(dict(payload, run=vars(args)), f, indent=2, allow_nan=False)
        f.write("\n")
