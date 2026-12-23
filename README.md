# Triad

**Token–residue bilinear attention with dual global context for drug–target interaction prediction**

Triad scores drug tokens against protein residues before pooling. It combines the resulting interaction features with separate global representations of the drug and the protein.

[Project page](https://seqnova.github.io/) · [CPU and GPU examples](#run-the-model-example) · [Training inputs](#train-with-precomputed-features) · [Model](train_ban2.py) · [Fold summaries](results/) · [Analysis code](reproduce.py)

## Recalculate the reported statistics

Download the repository or clone it, then run the commands below from the repository root. The numerical analysis uses only the Python standard library. It was checked with Python 3.10.

```bash
python -B -m unittest -v test_reproduce
python -B reproduce.py --output reports
```

The tests check fold alignment, summary values, confidence intervals, multiple testing and CSV export. Expect 12 passing tests and 16 CSV files in `reports/`. Use a new or empty output directory for each run. Run `python -B reproduce.py` to preview the main comparisons without creating files.

For example, open `reports/table6.csv` and compare these two rows from the DrugBank cold-protein ablation.

| Contrast | Mean AUROC difference | Holm-adjusted p |
|---|---:|---:|
| D − A | +0.0247 | 0.0666 |
| (D − C) − (B − A) | +0.0126 | 0.0282 |

The first row compares the two configurations directly. The second asks whether the gain from bilinear pooling changes with the drug representation. Only the interaction reached the 0.05 significance threshold after correction.

## Run the model example

Choose **one** environment below. Both run [smoke_test.py](smoke_test.py) for one epoch on a small synthetic dataset. The script creates its inputs in a temporary directory and removes them on exit. It checks the device recorded in the saved weights, verifies that those weights are finite, and recalculates AUROC and AUPRC from the exported labels and probabilities. You do not need benchmark files or pretrained encoders for this example.

### CPU

Run these commands from the repository root on Apple Silicon. For a CPU-only Linux environment, run `python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu` after activation and before installing [requirements.txt](requirements.txt).

```bash
python3.10 -m venv .venv-triad
source .venv-triad/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B smoke_test.py
```

The example defaults to CPU even on a GPU host. A successful run prints `Synthetic check passed on cpu.`

### NVIDIA GPU on Linux

Use Linux x86-64, Python 3.10 and an NVIDIA GPU with a driver compatible with CUDA 12.1. Check that `nvidia-smi` lists the GPU. Start in a fresh shell at the repository root. [requirements-cu121.txt](requirements-cu121.txt) selects [PyTorch 2.1.0 for CUDA 12.1](https://pytorch.org/get-started/previous-versions/#v210) and includes the other model dependencies.

```bash
nvidia-smi
python3.10 -m venv .venv-cu121
source .venv-cu121/bin/activate
python -m pip install -r requirements-cu121.txt
python -m pip check
python -B smoke_test.py --device cuda:0
```

Look for `Device: cuda:0` with the GPU name, PyTorch version and CUDA build, then `Synthetic check passed on cuda:0.` An explicit CUDA request stops with an error if CUDA or the requested index is unavailable. Check the installed build and visible GPUs with the following command.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

`cuda` is shorthand for `cuda:0`. Indices refer to visible GPUs. To use the second GPU on a host with two GPUs, run `python -B smoke_test.py --device cuda:1`. If you expose just that GPU with `CUDA_VISIBLE_DEVICES=1`, use `--device cuda:0` inside the process.

**Validation status.** The CPU example was tested on Apple Silicon. CUDA selection and error handling were checked without NVIDIA hardware. A run on an NVIDIA GPU remains unverified. Synthetic scores are only a software check.

## Train with precomputed features

The [trainer](train_ban2.py) requires your own splits and aligned feature arrays. The fold summaries in `results/` are inputs for statistical analysis only. The following layout illustrates random fold 0 for a dataset named `drugbank`.

```text
data/splits/drugbank/
  smiles.csv
  protein.csv
  random/fold0/train/samples.csv
  random/fold0/valid/samples.csv
  random/fold0/test/samples.csv
features/triad/drugbank/
  drugtokens.npy
  proteinsembeddings-base.npy
  extraction.json                 (optional integrity metadata)
```

- Use `smiles,sequence,interactions` as the CSV header in each `samples.csv`. The first two columns are zero-based drug and protein row indices. The last is a binary label. Include both classes in the validation and test sets.
- Store one matrix per drug in `drugtokens.npy` (tokens × 768) and one per protein in `proteinsembeddings-base.npy` (residues × 640), in the row order of `smiles.csv` and `protein.csv` respectively. Only load trusted arrays because the loader allows pickled objects for variable-length features.
- See `fixtures()` in [smoke_test.py](smoke_test.py) for a working input example and the hash fields in `extraction.json`. Without that metadata the trainer warns that cache provenance is unverified.
- To use other directories, set `TRIAD_DATA_ROOT` (default `data/`), `TRIAD_FEATURE_ROOT` (default `features/triad/`) or `TRIAD_OUTPUT_ROOT` (default `outputs/triad/`). The data root contains `splits/` and the feature root contains the dataset directory.

With those inputs in place, run one fold on the first visible GPU.

```bash
python -B train_ban2.py --dataset drugbank --type random --fold-ids 0 \
  --device cuda:0 --opt adam --lr 1e-4 --epoch 150 --patience 6 --batch 64 \
  --seed 1 --output_file triad_gpu_f0 --save-best --dump-dir outputs/predictions
```

Use `--device cpu` to train on CPU. The trainer defaults to `--device auto`, which uses the first visible CUDA GPU when available and otherwise uses CPU. Its legacy `--cuda N` option now explicitly requires GPU `N`. Use only one device option.

Choose `random`, `cold-protein` or `cold-drug` with `--type`. Set `--fold-ids 0,2` to run two specific folds. With no fold options or `TRIAD_FOLDS` override, the trainer runs folds 0 through 4. Use a new `--output_file` tag for each run to avoid overwriting files.

The example selects the epoch with the highest validation AUROC and writes these files under the default paths. A relative `--dump-dir` is resolved from the working directory.

| Output | Path |
|---|---|
| Metrics and run settings, including the device and software versions | `outputs/triad/drugbank/newresult/triad_gpu_f0/final/triad_gpu_f0_avg.json` |
| Saved model weights | `outputs/triad/drugbank/newmodel/triad_gpu_f0/fold0/triad_gpu_f0.pt` |
| Test labels and probabilities | `outputs/predictions/triad_gpu_f0_fold0.npz` |

## Report guide

The inputs in `results/` are fold metrics and counts. The script recalculates statistics from those inputs. It does not retrain the benchmark models or reconstruct per-pair predictions. Raw benchmark records, encoder weights, feature caches and third-party implementations are outside this release.

| Outputs in `reports/` | What the script calculates |
|---|---|
| `table1.csv` | Negative counts and positive percentages from the seven dataset totals |
| `table2_available.csv` | Five-fold AUROC means and standard deviations for 60 of 72 groups |
| `table3.csv` | 104 cold-drug summaries from the available metrics |
| `table4.csv` | DrugBank AUROC differences between Triad and four comparators |
| `table5.csv`, `table6.csv` | Five ablation configurations, seven paired differences and one interaction |
| `table7.csv`, `figure7.csv` | Transfer results for six targets and the three plotted comparisons |
| `tableS2.csv`, `tableS2_exploratory.csv` | DrugBank comparisons with DrugBAN and FusionDTI-CAN |
| `tableS3.csv`, `overlap_summary.csv` | Train, validation and test overlap before and after filtering |
| `tableS4.csv` | Paired changes in AUROC and AUPRC after filtering DrugBank random folds |
| `tableS5.csv` | Summary metrics for two DACMF-DTI decision rules on filtered random folds |
| `optimizer_exploratory.csv`, `entropy_independent.csv` | Optimiser comparisons and separate attention-entropy summaries |

**Coverage.** The Table 2 calculation excludes Triad and MML-DTI under random and cold-protein splits on SNAP, DRH and Kinase because the historical input versions have not been confirmed. No overall ranking is computed. For the original cold-drug DACMF-DTI runs, Table 3 includes only AUROC and AUPRC. The original threshold-dependent decisions could not be verified. The filtered random folds in Table S5 come from a separate experiment.

## Statistical conventions

- Match folds by ID and weight each fold equally. Table 2 uses population SD for random and cold-protein results and sample SD for cold-drug results. The `manuscript_sd` field selects the corresponding value. Round only after computing the statistics.
- Paired tests use five within-fold differences, a two-sided t test with four degrees of freedom and unadjusted 95% intervals. The folds share training records. Table S4 uses filtered minus original scores paired by fold number.
- Holm correction covers four comparisons per protocol in Table 4, eight contrasts in Table 6 and six fine-tuning comparisons in Table 7. Figure 7 selects three rows after that adjustment. The additional baseline and optimiser comparisons are exploratory.
- A and B use a pooled drug representation with additive and bilinear interactions, respectively. C and D use token inputs with the same two operators. E adds the pooled drug representation to D.
- The transfer models had different source training protocols. Triad used all DrugBank records. The MML-DTI reference used the training and validation partitions of random fold 0.

## Attribution

Triad builds on [MML-DTI](https://github.com/NENUBioCompute/MML-DTI) and draws on the bilinear pooling design of [DrugBAN](https://github.com/peizhenbai/DrugBAN). The other comparison methods are [DACMF-DTI](https://github.com/hey-xw/DACMF-DTI), [BINDTI](https://github.com/plhhnu/BINDTI), [NFSA-DTI](https://github.com/xiaofeinb233/NFSA_DTI) and [FusionDTI](https://github.com/ZhaohanM/FusionDTI). See [CITATION.cff](CITATION.cff) for the software citation and record the commit used for an analysis.
