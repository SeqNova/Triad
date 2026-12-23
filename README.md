# Triad

**Token–residue bilinear attention with dual global context for drug–target interaction prediction**

Triad scores drug tokens against protein residues before pooling. It combines the resulting interaction features with separate global representations of the drug and the protein.

[Project page](https://seqnova.github.io/) · [Model and training loop](train_ban2.py) · [Fold summaries](results/) · [Analysis code](reproduce.py)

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

## Check the model on a CPU

This optional test uses synthetic features and labels, runs one training epoch and checks the exported predictions. It exercises the Triad implementation independently of the statistical analysis. The synthetic scores have no biological interpretation.

```bash
python3.10 -m venv .venv-triad
source .venv-triad/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B smoke_test.py
```

On Linux with a CPU-only installation, run `python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu` before installing the requirements. On Apple Silicon, use the commands above as written.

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
