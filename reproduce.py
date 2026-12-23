"""Recalculate manuscript summaries from de-identified fold metrics."""

import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
DATASETS = ("DrugBank", "SNAP", "DRH", "Kinase")
SPLITS = ("random", "cold-protein", "cold-drug")
CONTROLS = ("MML-DTI", "DACMF-DTI", "BINDTI", "NFSA-DTI")
TARGETS = ("SNAP", "DRH", "BindingDB-bal", "Kinase", "KIBA", "Davis")
METRICS = ("AUROC", "AUPRC", "ACC", "Precision", "Recall", "F1")
T_CRIT = 2.7764451051977987  # t(4), 97.5th percentile


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, count):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == count, f"Expected {count} rows for {name}")
    return rows


def by_fold(rows, *keys):
    """Require exactly one observation per fold and order by fold ID."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in groups.items():
        group.sort(key=lambda r: int(r["fold"]))
        check([int(r["fold"]) for r in group] == list(range(5)),
              f"Invalid or duplicated fold IDs in {key}")
    return dict(groups)


def values(rows, metric="AUROC"):
    x = [float(r[metric]) for r in rows]
    check(all(0 <= v <= 1 for v in x), f"Invalid {metric}")
    return x


def summary(x):
    return dict(mean=st.mean(x), sample_sd=st.stdev(x), population_sd=st.pstdev(x))


def diff(x, y):
    check(len(x) == len(y) == 5, "Expected matched five-fold results")
    return [a - b for a, b in zip(x, y)]


def paired(d):
    """Two-sided one-sample t test of five paired differences against zero."""
    check(len(d) == 5, "The analytic t tail below applies only to df = 4")
    delta = st.mean(d)
    se = st.stdev(d) / math.sqrt(5)
    check(se > 0, "Paired t test is undefined for constant differences")
    # For t(4), the two-sided tail is 1 - 1.5*z + 0.5*z**3,
    # where z = abs(t) / sqrt(4 + t**2). Factor for numerical stability.
    h = math.hypot(delta, 2 * se)
    z = abs(delta) / h
    one_minus_z = (2 * se / h) ** 2 / (1 + z)
    p = min(1.0, one_minus_z ** 2 * (1 + 0.5 * z))
    return dict(delta=delta, ci_low=delta - T_CRIT * se, ci_high=delta + T_CRIT * se,
                wins=sum(v > 0 for v in d), p_raw=p)


def holm(rows):
    """Adjust one family, enforcing monotonicity in sorted p-value order."""
    out = [r.copy() for r in rows]
    previous = 0.0
    for i, row in enumerate(sorted(out, key=lambda r: r["p_raw"])):
        p = row["p_raw"]
        check(0 <= p <= 1, "Invalid p-value")
        previous = min(1.0, max(previous, (len(rows) - i) * p))
        row["p_Holm"] = previous
    return out


def datasets(out):
    totals = {}
    for row in read("datasets", 7):
        n, pos = int(row["total"]), int(row["positive"])
        totals[row["dataset"]] = n
        out["table1"].append(dict(**row, negative=n-pos, positive_pct=100*pos/n))
    return totals


def benchmarks(out, totals):
    cold = read("cold_drug", 100)
    for row in cold:
        n = int(row["frozen_n"])
        if row["model"] == "DACMF-DTI":
            check(all(not row[k] for k in METRICS[2:]), "Unexpected threshold-dependent values")
            continue
        successes = float(row["ACC"]) * n
        check(abs(successes - round(successes)) < 1e-6, "Incompatible cold-drug denominator")
    groups = by_fold(cold + read("benchmark", 215), "dataset", "protocol", "model")
    models = ("Triad",) + CONTROLS + ("DrugBAN",)
    expected = {(ds, sp, m) for ds in DATASETS for sp in SPLITS for m in models}
    extra = {("DrugBank", sp, "FusionDTI-CAN") for sp in SPLITS}
    # These combinations lack an established match to the benchmark input version.
    withheld = {(ds, sp, m) for ds in DATASETS[1:] for sp in SPLITS[:2]
                for m in ("Triad", "MML-DTI")}
    check(set(groups) == (expected - withheld) | extra, "Unexpected benchmark coverage")
    for (ds, sp, model), rows in sorted(groups.items()):
        if model != "FusionDTI-CAN":
            stats = summary(values(rows))
            sd = stats["sample_sd" if sp == "cold-drug" else "population_sd"]
            out["table2_available"].append(dict(dataset=ds, protocol=sp, model=model,
                                                manuscript_sd=sd, **stats))
        if sp == "cold-drug" and model in models[:5]:
            check(sum(int(r["frozen_n"]) for r in rows) == totals[ds], "Test fold sizes")
            for metric in (METRICS[:2] if model == "DACMF-DTI" else METRICS):
                out["table3"].append(dict(dataset=ds, model=model, metric=metric,
                                          **summary(values(rows, metric))))

    for sp in SPLITS:
        triad = groups["DrugBank", sp, "Triad"]
        family = []
        for model in CONTROLS:
            comparator = groups["DrugBank", sp, model]
            family.append(dict(protocol=sp, comparator=model,
                               **paired(diff(values(triad), values(comparator)))))
        out["table4"].extend(holm(family))
        for model in ("Triad", "DrugBAN", "FusionDTI-CAN"):
            group = groups["DrugBank", sp, model]
            for metric in METRICS[:2]:
                x = values(group, metric)
                out["tableS2"].append(dict(protocol=sp, model=model, metric=metric, **summary(x)))
                if model != "Triad":
                    d = diff(values(triad, metric), x)
                    out["tableS2_exploratory"].append(
                        dict(protocol=sp, comparator=model, metric=metric, **paired(d)))
    return groups


def ablation(out):
    arms = {}
    for (arm,), group in by_fold(read("ablation", 25), "arm").items():
        arms[arm] = values(group)
        for metric in METRICS:
            out["table5"].append(dict(arm=arm, metric=metric, **summary(values(group, metric))))
    contrasts = {b + "-" + a: diff(arms[b], arms[a])
                 for a, b in ("AB", "CD", "AC", "BD", "DE", "AD", "AE")}
    contrasts["(D-C)-(B-A)"] = diff(contrasts["D-C"], contrasts["B-A"])
    out["table6"] = holm([dict(contrast=k, **paired(d)) for k, d in contrasts.items()])


def transfer(out):
    rows = read("transfer", 72)
    ft = by_fold([r for r in rows if r["mode"] == "finetune"], "dataset", "model")
    zero = {(r["dataset"], r["model"]): values([r])[0]
            for r in rows if r["mode"] == "zeroshot" and not r["fold"]}
    contrasts = []
    for ds in TARGETS:
        a, b = (ds, "Triad"), (ds, "MML-DTI")
        x, y = values(ft[a]), values(ft[b])
        contrasts.append(dict(dataset=ds, zero_Triad=zero[a], zero_MML=zero[b],
                              zero_delta=zero[a]-zero[b], tuned_Triad=st.mean(x),
                              tuned_Triad_sd=st.stdev(x), tuned_MML=st.mean(y),
                              tuned_MML_sd=st.stdev(y), **paired(diff(x, y))))
    out["table7"] = holm(contrasts)
    # Select the plotted targets after adjusting all six tests in Table 7.
    out["figure7"] = [r.copy() for r in out["table7"] if r["dataset"] in DATASETS[1:]]


def sensitivity(out, groups):
    overlap = by_fold(read("overlap", 30), "protocol", "family")
    for (sp, family), rows in overlap.items():
        def total(field):
            return sum(int(r[field]) for r in rows)

        n = total("ntest")
        train, both = total("test_rows_in_train"), total("test_rows_in_train_or_valid")
        fold_sizes = {sum(int(r[k]) for k in ("ntrain", "nvalid", "ntest")) for r in rows}
        check(len(fold_sizes) == 1, "Inconsistent split sizes")
        size = fold_sizes.pop()
        if family == "dedup":
            check(both == 0 and total("train_valid_shared_pairs") == 0, "Overlap after filtering")
        out["overlap_summary"].append(dict(
            protocol=sp, family=family, per_fold_total=size, test=n, train_match=train,
            validation_only=both-train, either=both, either_pct=100*both/n,
            outside_test_sets=size-n))
    for f, (orig, clean) in enumerate(zip(overlap["random", "original"], overlap["random", "dedup"])):
        train = int(orig["test_rows_in_train"])
        out["tableS3"].append(dict(fold=f+1, original_test=int(orig["ntest"]), train_match=train,
                                   validation_only=int(orig["test_rows_in_train_or_valid"])-train,
                                   either=int(orig["test_rows_in_train_or_valid"]),
                                   filtered_test=int(clean["ntest"]),
                                   filtered_match=int(clean["test_rows_in_train_or_valid"])))
    out["tableS3"].append(dict(fold="Total", **{
        k: sum(row[k] for row in out["tableS3"]) for k in out["tableS3"][0] if k != "fold"}))

    scores = by_fold(read("sensitivity", 50), "model", "family")
    models = ("Triad", "DACMF-DTI", "DrugBAN", "BINDTI", "NFSA-DTI")
    for model in models:
        for family in ("original", "dedup"):
            rows = scores[model, family]
            for row, split in zip(rows, overlap["random", family]):
                check((row["n_test"], row["n_positive"]) == (split["ntest"], split["test_pos"]),
                      f"Test size mismatch for {model}")
    for metric in METRICS[:2]:
        for model in models:
            original = values(scores[model, "original"], metric)
            filtered = values(scores[model, "dedup"], metric)
            reference = values(groups["DrugBank", "random", model], metric)
            check(max(map(abs, diff(reference, original))) < 1e-6, f"Score mismatch for {model}")
            changes = diff(filtered, original)
            ci = paired(changes)
            out["tableS4"].append(dict(
                model=model, metric=metric, original=st.mean(original), filtered=st.mean(filtered),
                filtered_minus_original=ci["delta"], ci_low=ci["ci_low"], ci_high=ci["ci_high"],
                folds_lower=sum(d < 0 for d in changes), n_folds=len(changes),
                original_sd=st.stdev(original), filtered_sd=st.stdev(filtered)))

    # S5 is an audit on the filtered random folds only.
    decisions = by_fold(read("dacmf_decisions", 5))[()]
    for row, split in zip(decisions, overlap["random", "dedup"]):
        check((row["n"], row["n_positive"]) == (split["ntest"], split["test_pos"]),
              "DACMF test size mismatch")
    for rule in ("z1_ge_050", "argmax"):
        metrics = {m: values(decisions, rule + "_" + m) for m in METRICS[2:5]}
        metrics["F1"] = [2*p*r/(p+r) if p+r else 0.0
                         for p, r in zip(metrics["Precision"], metrics["Recall"])]
        for metric, x in metrics.items():
            out["tableS5"].append(dict(rule=rule, metric=metric, **summary(x)))

    opt = by_fold(read("optimizer", 5))[()]
    reference = values(opt, "MML_DTI_reference_AUROC")
    check(reference == values(groups["DrugBank", "cold-protein", "MML-DTI"]),
          "Optimizer reference mismatch")
    for name in ("Triad_Adam", "Triad_SGD"):
        x = values(opt, name + "_AUROC")
        out["optimizer_exploratory"].append(dict(
            model=name, mean=st.mean(x), sample_sd=st.stdev(x), MML_mean=st.mean(reference),
            **paired(diff(x, reference))))


def descriptive(out):
    for (ds,), rows in by_fold(read("entropy", 35), "dataset").items():
        x = values(rows, "entropy")
        out["entropy_independent"].append(dict(dataset=ds, minimum=min(x), maximum=max(x),
                                               **summary(x)))


def calculate():
    out = defaultdict(list)
    totals = datasets(out)
    groups = benchmarks(out, totals)
    ablation(out)
    transfer(out)
    sensitivity(out, groups)
    descriptive(out)
    return dict(out)


def save(out, path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError("Please give a new or empty output directory")
    for name, rows in out.items():
        with (path / (name + ".csv")).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, help="Write report CSVs in a new or empty directory")
    args = cli.parse_args()
    out = calculate()
    print("Table 2 covers 60 of 72 groups. No overall ranking is calculated.")
    print("Table 3 includes 104 model-metric summaries. DACMF-DTI contributes AUROC and AUPRC only.")
    print("Table 4, paired DrugBank AUROC differences and within-protocol Holm p-values")
    for r in out["table4"]:
        print(f"  {r['protocol']:12} {r['comparator']:12} {r['delta']:+.6f}  {r['p_Holm']:.8g}")
    print("Exploratory Triad minus FusionDTI-CAN AUROC differences with unadjusted 95% CIs")
    for r in out["tableS2_exploratory"]:
        if r["comparator"] == "FusionDTI-CAN" and r["metric"] == "AUROC":
            print(f"  {r['protocol']:12} {r['delta']:+.9f}  [{r['ci_low']:+.9f}, {r['ci_high']:+.9f}]")
    print("Table S4, filtered minus original on the same DrugBank random fold IDs")
    for r in out["tableS4"]:
        print(f"  {r['model']:10} {r['metric']:5} {r['original']:.4f} -> {r['filtered']:.4f}  "
              f"{r['filtered_minus_original']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  "
              f"lower in {r['folds_lower']}/{r['n_folds']}")
    if args.output:
        save(out, args.output)
        print(f"Wrote {len(out)} reports to {args.output}")
    else:
        print(f"Calculated {len(out)} reports. Use --output to save them.")


if __name__ == "__main__":
    main()
