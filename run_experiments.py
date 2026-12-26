"""Run development experiments or apply a frozen selection to an official test file."""

import argparse
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from wifi_experiment import (
    ARCHIVE_URL, MISSING_RSSI, SOURCE_URL, UNDETECTED, Dataset, ForestInputs, Protocol,
    augment_scans, choose_augmentation, encode_missing, fit_model, grouped_folds,
    lr_parameters, margin_contributions, outage_metrics, outage_scenarios, predict_lr_scenarios,
)


HERE = Path(__file__).resolve().parent
MEANS = [
    "accuracy", "macro_f1", "accuracy_drop_pp", "affected_fraction", "mean_lost",
]
CASE_COLUMNS = [
    "model", "fold", "row", "true_label", "rival_label", "k", "lost", "margin_before",
    "margin_after", "margin_change", "sum_contributions", "probability_before", "probability_after",
    "changed_leaves", "tree_count", "trees_true_score_down", "trees_rival_score_up",
]


def csv(frame, output, name):
    pd.DataFrame(frame).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")


def write_json(output, name, value):
    target = output / f"{name}.json"
    staged = target.with_suffix(".json.tmp")
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(target)


def model_differences(runs, output):
    keys = ["fold", "fault", "k", "repeat"]
    current = runs.loc[runs.p == 0].groupby(keys + ["model"], as_index=False)[
        ["n", "accuracy", "macro_f1"]
    ].mean()
    paired = current.pivot(index=keys, columns="model", values=["n", "accuracy", "macro_f1"])
    np.testing.assert_array_equal(paired["n", "LR"], paired["n", "RF"])
    table = paired.index.to_frame(index=False)
    table["n"] = paired["n", "LR"].to_numpy(dtype=int)
    table["lr_accuracy"] = paired["accuracy", "LR"].to_numpy()
    table["rf_accuracy"] = paired["accuracy", "RF"].to_numpy()
    table["rf_minus_lr_pp"] = 100 * (table.rf_accuracy - table.lr_accuracy)
    table["rf_minus_lr_macro_f1"] = (paired["macro_f1", "RF"] - paired["macro_f1", "LR"]).to_numpy()
    csv(table, output, "model_paired")


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def provenance(training, protocol, jobs):
    return {
        "status": "running",
        "data_source": SOURCE_URL,
        "data_archive": ARCHIVE_URL,
        "training_file": str(training.resolve()),
        "training_sha256": digest(training),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "matplotlib",
        )},
        "source_sha256": {
            name: digest(HERE / name) for name in ("run_experiments.py", "wifi_experiment.py")
        },
        "protocol": asdict(protocol),
        "rf_jobs": jobs,
        "blas_threads": 2,
    }


def profile(data, folds, output):
    detections = (data.scans != UNDETECTED).sum(axis=1)
    write_json(output, "dataset_profile", {
        "scans": len(detections), "aps": len(data.aps), "classes": len(data.labels),
        "collection_locations": int(np.unique(data.groups).size),
        "aps_ever_detected": int(np.count_nonzero((data.scans != UNDETECTED).any(axis=0))),
        "missing_signal_fraction": float((data.scans == UNDETECTED).mean()),
        "visible_ap_quantiles": dict(zip(
            ("min", "q25", "median", "q75", "max"),
            np.quantile(detections, (0, .25, .5, .75, 1)).tolist(),
        )),
    })
    labels = np.asarray(data.labels, dtype=str)[data.truth]
    fold_id = np.empty(len(labels), dtype=np.int16)
    fold_checks = []
    class_counts = []
    for number, (train, val) in enumerate(folds, 1):
        fold_id[val] = number
        fold_checks.append({
            "fold": number, "train_n": len(train), "validation_n": len(val),
            "train_locations": np.unique(data.groups[train]).size,
            "validation_locations": np.unique(data.groups[val]).size,
            "shared_locations": np.intersect1d(data.groups[train], data.groups[val]).size,
        })
        for label in data.labels:
            class_counts.append({
                "fold": number, "label": label,
                "train_n": int(np.count_nonzero(labels[train] == label)),
                "validation_n": int(np.count_nonzero(labels[val] == label)),
            })
    csv({"row": np.arange(len(labels)), "label": labels, "location_group": data.groups,
         "visible_aps": detections, "validation_fold": fold_id}, output, "folds")
    csv(fold_checks, output, "fold_checks")
    csv(class_counts, output, "fold_class_counts")
    csv({"ap": data.aps, "detected_scans": (data.scans != UNDETECTED).sum(axis=0)}, output, "ap_counts")


def baseline_fits(data, folds, protocol, jobs, output):
    rows = []
    fits = []
    for number, (train, val) in enumerate(folds, 1):
        x_train = data.scans[train]
        y_train, y_val = data.truth[train], data.truth[val]
        train_rssi, val_rssi = encode_missing(x_train), encode_missing(data.scans[val])
        scaler = StandardScaler().fit(train_rssi)
        fitted = {}
        print(f"E1 fold {number}/{len(folds)}: fitting baseline candidates", flush=True)
        for name, candidates in (("LR", protocol.c_values), ("RF", protocol.leaf_sizes)):
            train_input = scaler.transform(train_rssi) if name == "LR" else train_rssi
            val_input = scaler.transform(val_rssi) if name == "LR" else val_rssi
            for parameter in candidates:
                started = time.monotonic()
                model = fit_model(name, parameter, x_train, y_train, protocol, jobs,
                                  scaler=scaler, seed=protocol.trees_seed)
                fitted[name, parameter] = model
                train_prediction = model.predict(train_input)
                val_prediction = model.predict(val_input)
                row = {
                    "fold": number, "model": name, "parameter": parameter,
                    "train_n": len(train), "validation_n": len(val),
                    "train_accuracy": (train_prediction == y_train).mean(),
                    "validation_accuracy": (val_prediction == y_val).mean(),
                    "train_macro_f1": f1_score(y_train, train_prediction, average="macro"),
                    "validation_macro_f1": f1_score(y_val, val_prediction, average="macro"),
                    "seconds": time.monotonic() - started,
                }
                if name == "LR":
                    row.update({
                        "train_log_loss": log_loss(y_train, model.predict_proba(train_input)),
                        "validation_log_loss": log_loss(y_val, model.predict_proba(val_input)),
                        "coefficient_l2": float(np.linalg.norm(model.coef_)),
                        "iterations": int(model.n_iter_.max()),
                    })
                rows.append(row)
                print(f"  {name} {parameter:g}: clean {row['validation_accuracy']:.2%}", flush=True)
        fits.append((scaler, fitted))
    baseline = pd.DataFrame(rows)
    csv(baseline, output, "baseline_cv")
    summaries = []
    chosen = {}
    for (name, parameter), block in baseline.groupby(["model", "parameter"]):
        summaries.append({
            "model": name, "parameter": parameter,
            "validation_accuracy": np.average(block.validation_accuracy, weights=block.validation_n),
            "validation_macro_f1": block.validation_macro_f1.mean(),
            "fold_sd_pp": 100 * block.validation_accuracy.std(),
            "train_accuracy": np.average(block.train_accuracy, weights=block.train_n),
        })
    summary = pd.DataFrame(summaries)
    for name, block in summary.groupby("model"):
        ordered = block.sort_values(
            ["validation_accuracy", "validation_macro_f1", "parameter"],
            ascending=[False, False, name == "LR"],
        )
        parameter = ordered.iloc[0].parameter
        chosen[name] = float(parameter) if name == "LR" else int(parameter)
    summary["selected"] = summary.parameter.eq(summary.model.map(chosen))
    csv(summary, output, "baseline_summary")
    print(f"E1 selected parameters: {chosen}", flush=True)
    return fits, baseline, chosen


def describe_bank(scenarios, aps, fold):
    return [{
        "fold": fold, "fault": s.fault, "k": s.k, "repeat": s.repeat,
        "ap_ids": " ".join(aps[col] for col in s.columns),
        "affected_n": int(np.count_nonzero(s.lost)), "signals_lost": int(s.lost.sum()),
    } for s in scenarios]


def measure_bank(fold, name, p, mask_seed, model_seed, scenarios, predictions, truth, class_count):
    rows = []
    for s, prediction in zip(scenarios, predictions, strict=True):
        metrics = outage_metrics(truth, predictions[0], prediction, s.lost, class_count)
        rows.append({
            "fold": fold, "model": name, "p": p, "mask_seed": mask_seed, "model_seed": model_seed,
            "fault": s.fault, "k": s.k, "repeat": s.repeat, **metrics,
        })
    return rows


def save_predictions(output, fold, rows, data, scenarios, variants, predictions):
    np.savez_compressed(
        output / f"predictions_fold_{fold:02d}.npz", row=rows, truth=data.truth[rows],
        classes=np.asarray(data.labels, dtype=str), model=np.array([v[0] for v in variants]),
        p=np.array([v[1] for v in variants]), mask_seed=np.array([v[2] for v in variants]),
        model_seed=np.array([v[3] for v in variants]),
        fault=np.array([s.fault for s in scenarios]), k=np.array([s.k for s in scenarios]),
        repeat=np.array([s.repeat for s in scenarios]), lost=np.stack([s.lost for s in scenarios]),
        prediction=np.stack(predictions).astype(np.int16),
    )


def summary_tables(runs, output):
    keys = ["model", "p", "fault", "k"]
    scenario_means = runs.groupby(keys + ["fold", "repeat"], as_index=False).mean(numeric_only=True)
    fold_rows = []
    for values, block in scenario_means.groupby(keys + ["fold"], sort=True):
        affected_drop = 100 * (
            block.affected_clean_correct - block.affected_correct
        ).sum() / block.affected_n.sum() if block.affected_n.sum() else np.nan
        fold_rows.append({
            **dict(zip(keys + ["fold"], values)), "n": int(block.n.iloc[0]),
            **block[MEANS].mean().to_dict(),
            "new_errors": block.new_errors.mean(),
            "recovered": block.recovered.mean(),
            "affected_drop_pp": affected_drop,
            "affected_n": block.affected_n.mean(),
            "affected_clean_correct": block.affected_clean_correct.mean(),
            "affected_correct": block.affected_correct.mean(),
            "fault_group_sd_pp": 100 * block.accuracy.std() if len(block) > 1 else 0.0,
        })
    folds = pd.DataFrame(fold_rows)
    csv(folds, output, "outage_fold_summary")
    result = []
    for values, block in folds.groupby(keys, sort=True):
        affected_count = block.affected_n.sum()
        affected_clean_accuracy = block.affected_clean_correct.sum() / affected_count if affected_count else np.nan
        affected_outage_accuracy = block.affected_correct.sum() / affected_count if affected_count else np.nan
        result.append({
            **dict(zip(keys, values)), "n": int(block.n.sum()),
            **{name: np.average(block[name], weights=block.n) for name in MEANS if name != "macro_f1"},
            "macro_f1": block.macro_f1.mean(),
            "new_errors": block.new_errors.sum(),
            "recovered": block.recovered.sum(),
            "fold_sd_pp": 100 * block.accuracy.std() if len(block) > 1 else np.nan,
            "fault_group_sd_pp": np.average(block.fault_group_sd_pp, weights=block.n),
            "affected_n": affected_count, "affected_clean_accuracy": affected_clean_accuracy,
            "affected_outage_accuracy": affected_outage_accuracy,
            "affected_drop_pp": 100 * (affected_clean_accuracy - affected_outage_accuracy),
        })
    summary = pd.DataFrame(result)
    csv(summary, output, "outage_summary_all")
    paired_keys = ["model", "fold", "model_seed", "fault", "k", "repeat"]
    base = runs.loc[runs.p == 0, paired_keys + ["accuracy", "macro_f1"]]
    gains = runs.loc[runs.p > 0].merge(base, on=paired_keys, suffixes=("", "_baseline"), validate="many_to_one")
    if len(gains) != int((runs.p > 0).sum()):
        raise ValueError("Some augmented evaluations are missing a paired baseline")
    gains["gain_pp"] = 100 * (gains.accuracy - gains.accuracy_baseline)
    gains["macro_f1_gain"] = gains.macro_f1 - gains.macro_f1_baseline
    csv(gains[paired_keys + ["p", "mask_seed", "n", "gain_pp", "macro_f1_gain"]],
        output, "augmentation_paired")
    model_differences(runs, output)
    return summary


def selected_results(summary, strength, output):
    selected = summary.loc[(summary.p == 0) | summary.p.eq(summary.model.map(strength))].copy()
    selected["training"] = np.where(selected.p == 0, "original", "masked")
    csv(selected, output, "outage_summary")
    return selected


def class_results(output, folds, strengths):
    matrices = {}
    dose = []
    for fold in folds:
        with np.load(output / f"predictions_fold_{fold:02d}.npz") as archive:
            labels = archive["classes"]
            class_ids = np.arange(len(labels))
            truth = archive["truth"]
            pred, lost = archive["prediction"], archive["lost"]
            common, = np.flatnonzero((archive["fault"] == "common") & (archive["k"] == max(archive["k"])))
            for model in strengths:
                for p in sorted({0.0, strengths[model]}):
                    trials = np.flatnonzero((archive["model"] == model) & (archive["p"] == p))
                    for scene in (0, common):
                        condition = "clean" if scene == 0 else f"common{archive['k'][scene]}"
                        matrix = np.mean([
                            confusion_matrix(truth, pred[trial, scene], labels=class_ids)
                            for trial in trials
                        ], axis=0)
                        key = model, p, condition
                        matrices[key] = matrices.get(key, 0) + matrix
                    for count in np.unique(lost[common]):
                        subset = lost[common] == count
                        dose.append({
                            "fold": fold, "model": model, "p": p, "lost_ap_count": int(count),
                            "n": int(subset.sum()),
                            "clean_accuracy": (pred[trials, 0][:, subset] == truth[subset]).mean(),
                            "outage_accuracy": (pred[trials, common][:, subset] == truth[subset]).mean(),
                        })
    matrix_rows = []
    recall_rows = []
    for (model, p, condition), matrix in matrices.items():
        for i, label in enumerate(labels):
            support = matrix[i].sum()
            recall_rows.append({
                "model": model, "p": p, "condition": condition, "label": label,
                "support": int(round(support)), "recall": matrix[i, i] / support if support else np.nan,
            })
            matrix_rows.extend({
                "model": model, "p": p, "condition": condition, "true_label": label,
                "predicted_label": predicted, "count": matrix[i, j],
            } for j, predicted in enumerate(labels))
    csv(matrix_rows, output, "confusion")
    csv(recall_rows, output, "class_recall")
    csv(dose, output, "loss_dose")


def count_matched(data, val, scenarios, models, clean_banks, scaler, protocol, fold):
    """Compare the common 5 AP fault with row-wise erasures of the same count."""
    index = next(i for i, s in enumerate(scenarios) if s.fault == "common")
    scene = scenarios[index]
    raw = data.scans[val]
    x = encode_missing(raw)
    y = data.truth[val]
    available = raw != UNDETECTED
    available[:, scene.columns] = False
    eligible = np.flatnonzero((scene.lost > 0) & (available.sum(axis=1) >= scene.lost))
    if not len(eligible):
        return []
    candidates = [np.flatnonzero(available[row]) for row in eligible]
    sample = x[eligible]
    erasures = scene.lost[eligible]
    rng = np.random.default_rng(protocol.outage_seed)
    results = []
    for repeat in range(0, protocol.matched_repeats + 1):
        if repeat > 0:
            altered = sample.copy()
            for row, (columns, count) in enumerate(zip(candidates, erasures)):
                altered[row, rng.choice(columns, size=count, replace=False)] = MISSING_RSSI
        for name, model in models.items():
            original = clean_banks[name]
            if repeat == 0:
                conditions = [("clean", original[0, eligible]), ("common", original[index, eligible])]
            else:
                model_input = scaler.transform(altered) if name == "LR" else altered
                conditions = [("matched_random", model.predict(model_input))]
            for condition, prediction in conditions:
                results.append({
                    "fold": fold, "model": name, "condition": condition, "repeat": repeat,
                    "k": scene.k, "n": len(eligible),
                    "excluded": int(np.count_nonzero(scene.lost)) - len(eligible),
                    "signals_lost": int(erasures.sum()) if condition != "clean" else 0,
                    "correct": int((prediction == y[eligible]).sum()),
                    "accuracy": (prediction == y[eligible]).mean(),
                })
    return results


def case_diagnostics(data, val, fold, scenarios, model, scaler, banks, name):
    """Explain all LR flips and one RF flip for each common-AP fault."""
    cases, details = [], []
    model_input = encode_missing(data.scans[val])
    for i, s in enumerate(scenarios):
        if s.fault != "common":
            continue
        truth = data.truth[val]
        flipped = np.flatnonzero((banks[0] == truth) & (banks[i] != truth))
        if not len(flipped):
            continue
        sample = model_input[flipped]
        fault = sample.copy()
        fault[:, s.columns] = MISSING_RSSI
        if name == "LR":
            weights, intercept = lr_parameters(model)
            first = scaler.transform(sample) @ weights.T + intercept
            second = scaler.transform(fault) @ weights.T + intercept
            for j, row in enumerate(flipped):
                actual, rival = truth[row], banks[i, row]
                before = first[j, actual] - first[j, rival]
                after = second[j, actual] - second[j, rival]
                contributions = margin_contributions(weights, scaler.scale_, sample[j], fault[j], actual, rival)
                np.testing.assert_allclose(contributions.sum(), after - before, rtol=1e-9, atol=1e-9)
                cases.append({
                    "model": name, "fold": fold, "row": int(val[row]), "k": s.k,
                    "true_label": data.labels[actual], "rival_label": data.labels[rival],
                    "lost": int(s.lost[row]), "margin_before": before, "margin_after": after,
                    "margin_change": after - before, "sum_contributions": float(contributions.sum()),
                })
                if j == 0:
                    details.extend({
                        "fold": fold, "row": int(val[row]), "k": s.k, "ap": data.aps[col],
                        "rssi_before": int(sample[j, col]), "contribution": float(contributions[col]),
                    } for col in s.columns if data.scans[val[row], col] != UNDETECTED)
        else:
            row = flipped[0]
            actual, rival = truth[row], banks[i, row]
            pair = np.stack((sample[0], fault[0])).astype(np.float32)
            probabilities = model.predict_proba(pair)
            leaves = model.apply(pair)
            tree_prob = np.stack([tree.predict_proba(pair) for tree in model.estimators_])
            before = probabilities[0, actual] - probabilities[0, rival]
            after = probabilities[1, actual] - probabilities[1, rival]
            cases.append({
                "model": name, "fold": fold, "row": int(val[row]), "k": s.k,
                "true_label": data.labels[actual], "rival_label": data.labels[rival],
                "lost": int(s.lost[row]), "margin_before": before, "margin_after": after,
                "margin_change": after - before, "probability_before": probabilities[0, actual],
                "probability_after": probabilities[1, actual],
                "changed_leaves": int((leaves[0] != leaves[1]).sum()),
                "tree_count": len(model.estimators_),
                "trees_true_score_down": int((tree_prob[:, 1, actual] < tree_prob[:, 0, actual]).sum()),
                "trees_rival_score_up": int((tree_prob[:, 1, rival] > tree_prob[:, 0, rival]).sum()),
            })
    return cases, details


def regularization_curve(rows, output):
    values = pd.DataFrame(rows)
    csv(values, output, "regularization_runs")
    metrics = ["train_accuracy", "train_log_loss", "validation_log_loss", "coefficient_l2", "accuracy"]
    folds = values.groupby(["C", "fold", "fault"], as_index=False).mean(numeric_only=True)
    summary = []
    for (c, fault), block in folds.groupby(["C", "fault"], sort=True):
        summary.append({
            "C": c, "fault": fault,
            **{key: np.average(block[key], weights=block.train_n if key.startswith("train_") else block.n)
               for key in metrics},
            "fold_sd_pp": 100 * block.accuracy.std(),
            "max_iterations_used": int(block.iterations.max()),
        })
    csv(summary, output, "regularization_curve")


def evaluate_fold(data, evaluated, train, val, fold, scaler, models, strengths, protocol, jobs,
                  output, *, dev_baselines=None, parameters, regularization=None):
    """Evaluate provided originals and each permitted training mask on a shared scenario bank."""
    scenarios = outage_scenarios(
        train.scans, evaluated.scans[val], data.aps, protocol,
        protocol.outage_seed if fold else protocol.final_outage_seed,
    )
    encoded = encode_missing(evaluated.scans[val])
    scaled = scaler.transform(encoded)
    forests = ForestInputs(encoded, scenarios)
    variants, banks, metrics, augment_stats = [], [], [], []

    def record(name, p, mask_seed, model_seed, model):
        bank = predict_lr_scenarios(model, scaler, scaled, scenarios) if name == "LR" else forests.predict(model)
        variants.append((name, p, mask_seed, model_seed))
        banks.append(bank)
        metrics.extend(measure_bank(fold, name, p, mask_seed, model_seed, scenarios, bank,
                                    evaluated.truth[val], len(data.labels)))
        return bank

    originals = {}
    for (name, model_seed), model in models.items():
        originals[name] = record(name, 0.0, -1, model_seed, model)

    cases, details, matched, regularization_records = [], [], [], []
    if dev_baselines is not None:
        original_models = {name: model for (name, _), model in models.items()}
        matched = count_matched(evaluated, val, scenarios, original_models, originals, scaler, protocol, fold)
        for name, model in original_models.items():
            found, changes = case_diagnostics(
                evaluated, val, fold, scenarios, model, scaler, originals[name], name,
            )
            cases.extend(found)
            details.extend(changes)
        for row in regularization.itertuples():
            model = dev_baselines["LR", row.parameter]
            scenes = [s for s in scenarios if s.fault == "clean" or s.k == max(protocol.outage_sizes)]
            pred = predict_lr_scenarios(model, scaler, scaled, scenes)
            for s, y_hat in zip(scenes, pred):
                regularization_records.append({
                    "C": row.parameter, "fold": fold, "fault": s.fault, "repeat": s.repeat,
                    "accuracy": (y_hat == evaluated.truth[val]).mean(), "n": len(val),
                    "train_n": row.train_n, "train_accuracy": row.train_accuracy,
                    "train_log_loss": row.train_log_loss, "validation_log_loss": row.validation_log_loss,
                    "coefficient_l2": row.coefficient_l2, "iterations": row.iterations,
                })

    for name, p_values in strengths.items():
        if not fold:
            seed_pairs = zip(protocol.final_seeds, protocol.final_mask_seeds)
        else:
            seed_pairs = ((protocol.trees_seed, seed) for seed in protocol.mask_seeds)
        seed_pairs = list(seed_pairs)
        for p in p_values:
            for seed, mask_seed in seed_pairs:
                masked = augment_scans(train.scans, protocol.scan_probability, p, mask_seed)
                erased = (train.scans != UNDETECTED) & (masked == UNDETECTED)
                augment_stats.append({
                    "fold": fold, "model": name, "p": p, "mask_seed": mask_seed, "n": len(masked),
                    "changed_scans": int(erased.any(axis=1).sum()),
                    "erased_signals": int(erased.sum()),
                    "visible_signals": int((train.scans != UNDETECTED).sum()),
                    "zero_signal_scans": int((masked == UNDETECTED).all(axis=1).sum()),
                })
                model = fit_model(name, parameters[name], masked, train.truth, protocol, jobs,
                                  scaler=scaler, seed=seed)
                record(name, p, mask_seed, seed if name == "RF" else -1, model)
            print(f"  {name} p={p:g}: {len(seed_pairs)} training seeds evaluated", flush=True)
    save_predictions(output, fold, val, evaluated, scenarios, variants, banks)
    return metrics, describe_bank(scenarios, data.aps, fold), augment_stats, cases, details, matched, regularization_records


def run_development(data, protocol, jobs, output):
    folds = grouped_folds(data, protocol)
    profile(data, folds, output)
    fits, baseline, parameters = baseline_fits(data, folds, protocol, jobs, output)
    metrics, masks, aug, cases, contributions, matched, reg = ([] for _ in range(7))
    for fold, ((train, val), (scaler, candidates)) in enumerate(zip(folds, fits), 1):
        print(f"E2–E5 fold {fold}/{len(folds)}: shared faults, explanations, and augmented fits", flush=True)
        original = {(name, protocol.trees_seed if name == "RF" else -1): candidates[name, p]
                    for name, p in parameters.items()}
        training = Dataset(data.scans[train], data.truth[train], data.labels, data.aps, data.groups[train])
        positive = {name: [p for p in protocol.mask_strengths if p > 0] for name in parameters}
        result = evaluate_fold(
            data, data, training, val, fold, scaler, original, positive, protocol, jobs, output,
            dev_baselines=candidates, parameters=parameters,
            regularization=baseline.loc[(baseline.fold == fold) & (baseline.model == "LR")],
        )
        for aggregate, rows in zip((metrics, masks, aug, cases, contributions, matched, reg), result):
            aggregate.extend(rows)
    runs = pd.DataFrame(metrics)
    csv(runs, output, "outage_runs")
    csv(masks, output, "outage_masks")
    csv(aug, output, "augmentation_masks")
    csv(pd.DataFrame(cases, columns=CASE_COLUMNS), output, "error_cases")
    csv(pd.DataFrame(contributions, columns=["fold", "row", "k", "ap", "rssi_before", "contribution"]),
        output, "case_contributions")
    csv(matched, output, "matched_deletions")
    regularization_curve(reg, output)
    summary = summary_tables(runs, output)
    strength, tradeoff = choose_augmentation(summary, protocol.clean_budget_pp)
    csv(tradeoff, output, "augmentation_cv")
    selected_results(summary, strength, output)
    class_results(output, range(1, len(folds) + 1), strength)
    print(f"E5 selected strengths: {strength}", flush=True)
    return parameters, strength


def run_final(training, evaluation, parameters, strength, protocol, jobs, output):
    scaler = StandardScaler().fit(encode_missing(training.scans))
    originals = {("LR", -1): fit_model(
        "LR", parameters["LR"], training.scans, training.truth, protocol, jobs, scaler=scaler,
    )}
    print("E6 fitting original random forests with the frozen model seeds", flush=True)
    for seed in protocol.final_seeds:
        originals["RF", seed] = fit_model(
            "RF", parameters["RF"], training.scans, training.truth, protocol, jobs, seed=seed,
        )
    p_values = {name: [p] if p > 0 else [] for name, p in strength.items()}
    result = evaluate_fold(
        training, evaluation, training, np.arange(len(evaluation.truth)), 0, scaler, originals,
        p_values, protocol, jobs, output, parameters=parameters,
    )
    metrics, masks, aug = result[:3]
    runs = pd.DataFrame(metrics)
    csv(runs, output, "outage_runs")
    csv(masks, output, "outage_masks")
    csv(pd.DataFrame(aug, columns=[
        "fold", "model", "p", "mask_seed", "n", "changed_scans", "erased_signals",
        "visible_signals", "zero_signal_scans",
    ]), output, "augmentation_masks")
    summary = summary_tables(runs, output)
    selected_results(summary, strength, output)
    class_results(output, (0,), strength)


def check_selection(selection, info, protocol):
    if (selection["status"] != "complete" or selection["stage"] != "dev"
            or selection["training_sha256"] != info["training_sha256"]):
        raise ValueError("E6 requires a completed development selection for these same training bytes")
    parameters = selection["parameters"]
    strengths = selection["mask_strengths"]
    if (set(parameters) != {"LR", "RF"} or set(strengths) != {"LR", "RF"}
            or parameters["LR"] not in protocol.c_values or parameters["RF"] not in protocol.leaf_sizes
            or any(p not in protocol.mask_strengths for p in strengths.values())):
        raise ValueError("Selected parameters must belong to the recorded development grid")
    source = selection["source_sha256"]
    if source != info["source_sha256"] or selection["packages"] != info["packages"]:
        print("E6 provenance: the current code or package versions differ from the development run",
              flush=True)
    info["development_source_sha256"] = source
    info["development_packages"] = selection["packages"]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("dev", "final"):
        command = commands.add_parser(stage)
        command.add_argument("--train-data", type=Path, default=HERE / "data" / "trainingData.csv")
        command.add_argument("--output", type=Path, default=HERE / "results" / (
            "development" if stage == "dev" else "final"
        ))
        command.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
        if stage == "final":
            command.add_argument("--selection", type=Path, required=True)
            command.add_argument("--test-data", type=Path, required=True)
    return parser.parse_args()


def main():
    args = arguments()
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1")
    if not args.train_data.is_file():
        raise FileNotFoundError(f"Place the UCI trainingData.csv at {args.train_data} or use --train-data.")
    if args.train_data.name.casefold() == "validationdata.csv":
        raise ValueError("Provide trainingData.csv as --train-data")
    started = time.monotonic()
    selection = json.loads(args.selection.read_text(encoding="utf-8")) if args.stage == "final" else None
    protocol = Protocol(**selection["protocol"]) if selection else Protocol()
    info = provenance(args.train_data, protocol, args.jobs)
    if selection:
        check_selection(selection, info, protocol)
    training = Dataset.read(args.train_data)
    info.update({"stage": args.stage, "train_rows": len(training.truth), "classes": list(training.labels),
                 "ap_columns": list(training.aps)})
    if selection:
        test_hash = digest(args.test_data)
        if test_hash == info["training_sha256"]:
            raise ValueError("The training file cannot be used as the official test file")
        evaluation = Dataset.read(args.test_data, training.labels, training.aps)
        info.update({"test_file": str(args.test_data.resolve()), "test_sha256": test_hash,
                     "test_rows": len(evaluation.truth), "development_selection_sha256": digest(args.selection)})

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output, "provenance", info)
    print(f"{args.stage}: {len(training.truth)} training scans, {len(training.aps)} WAPs, "
          f"{len(training.labels)} classes", flush=True)
    try:
        with threadpool_limits(limits=info["blas_threads"], user_api="blas"):
            if args.stage == "dev":
                parameters, strength = run_development(training, protocol, args.jobs, args.output)
            else:
                parameters, strength = selection["parameters"], selection["mask_strengths"]
                run_final(training, evaluation, parameters, strength, protocol, args.jobs, args.output)
    except (Exception, KeyboardInterrupt) as error:
        info.update({"status": "failed", "error": str(error)})
        write_json(args.output, "provenance", info)
        raise

    info.update({"status": "complete", "seconds": round(time.monotonic() - started, 2),
                 "parameters": parameters, "mask_strengths": strength})
    write_json(args.output, "provenance", info)
    if args.stage == "dev":
        write_json(args.output, "selection", info)
    print(f"{args.stage}: results saved to {args.output} after {info['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
