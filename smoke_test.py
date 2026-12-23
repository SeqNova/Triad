"""Run one synthetic Triad epoch on CPU or a specified NVIDIA GPU."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from experiment import file_hash, parse_device


def table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def fixtures(root):
    rng = np.random.default_rng(317)
    index = root / "data" / "splits" / "synthetic"
    for name in ("smiles", "protein"):
        table(index / f"{name}.csv", [name], [[f"{name}{i}"] for i in range(6)])
    for i, part in enumerate(("train", "valid", "test")):
        pairs = [(2*i+j, 2*i+k, int(j == k)) for j in range(2) for k in range(2)]
        table(index / "random" / "fold0" / part / "samples.csv",
              ["smiles", "sequence", "interactions"], pairs)
    cache = root / "features" / "synthetic"
    cache.mkdir(parents=True)
    hashes = {}
    for name, shape in (("drugtokens.npy", (6, 4, 768)), ("proteinsembeddings-base.npy", (6, 5, 640))):
        np.save(cache / name, rng.normal(size=shape).astype(np.float32), allow_pickle=False)
        hashes[name] = {"sha256": file_hash(cache / name)}
    meta = {"dataset": "synthetic", "smiles_sha256": file_hash(index / "smiles.csv"),
            "protein_sha256": file_hash(index / "protein.csv"), "cache_files": hashes}
    (cache / "extraction.json").write_text(json.dumps(meta), encoding="utf-8")


def check(root, device):
    with np.load(root / "scores" / "triad_fold0.npz", allow_pickle=False) as saved:
        labels, scores = saved["y_true"], saved["y_score"]
    np.testing.assert_array_equal(labels, [1, 0, 0, 1])
    if scores.shape != labels.shape or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid test probabilities")
    out = root / "out" / "synthetic"
    checkpoint = out / "newmodel" / "triad" / "fold0" / "triad.pt"
    summary = out / "newresult" / "triad" / "final" / "triad_avg.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    fold, = data["folds"]
    if fold["fold"] != 0 or fold["best_epoch"] != 1 or not checkpoint.stat().st_size:
        raise ValueError("Expected one completed epoch and a saved checkpoint")
    if data["run"]["device"] != device:
        raise ValueError(f"Trainer did not report the requested device {device}")
    # Inspect where the trainer saved each tensor. Keep the verification on CPU.
    import torch
    locations = set()

    def on_cpu(storage, location):
        locations.add(location)
        return storage

    weights = torch.load(checkpoint, map_location=on_cpu, weights_only=True)
    if not weights or locations != {device}:
        raise ValueError(f"Expected weights from {device}, got {sorted(locations)}")
    if not all(torch.isfinite(tensor).all().item() for tensor in weights.values()):
        raise ValueError("Non-finite checkpoint weights")
    for row in (fold, data["average"]):
        np.testing.assert_allclose(row["AUC_test"], roc_auc_score(labels, scores))
        np.testing.assert_allclose(row["AUPRC"], average_precision_score(labels, scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=parse_device, default="cpu",
                        help="cpu (default), cuda or cuda:N. An explicit GPU request must run on CUDA.")
    device = parser.parse_args().device
    with tempfile.TemporaryDirectory(prefix="triad-smoke-") as tmp:
        root = Path(tmp)
        fixtures(root)
        env = dict(os.environ, TRIAD_DATA_ROOT=str(root / "data"),
                   TRIAD_FEATURE_ROOT=str(root / "features"), TRIAD_OUTPUT_ROOT=str(root / "out"),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1")
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        script = Path(__file__).resolve().with_name("train_ban2.py")
        cmd = [sys.executable, "-B", str(script), "--dataset", "synthetic", "--type", "random",
               "--fold-ids", "0", "--epoch", "1", "--batch", "2", "--save-best",
               "--output_file", "triad", "--dump-dir", "scores", "--device", device]
        print(f"Testing one synthetic epoch on {device}.", flush=True)
        result = subprocess.run(cmd, env=env, cwd=root)
        if result.returncode:
            raise SystemExit(result.returncode)
        check(root, device)
    print(f"Synthetic check passed on {device}. Verified the checkpoint device, weights, "
          "labels, probabilities, AUROC and AUPRC.")


if __name__ == "__main__":
    main()
