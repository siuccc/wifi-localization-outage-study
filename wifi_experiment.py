"""Shared data, models and metrics for the Wi-Fi outage experiments."""

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


UNDETECTED = 100
MISSING_RSSI = -110
LOCATION = ["BUILDINGID", "FLOOR", "LONGITUDE", "LATITUDE"]
SOURCE_URL = "https://archive.ics.uci.edu/dataset/310/ujiindoorloc"
ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip"


@dataclass(frozen=True)
class Protocol:
    folds: int = 5
    split_seed: int = 42
    c_values: tuple = (0.01, 0.1, 1.0, 10.0, 100.0)
    leaf_sizes: tuple = (1, 5, 10)
    trees: int = 200
    trees_seed: int = 42
    max_iter: int = 1000
    outage_sizes: tuple = (5, 10, 20)
    outage_repeats: int = 20
    outage_seed: int = 42
    matched_repeats: int = 20
    scan_probability: float = 0.5
    mask_strengths: tuple = (0.0, 0.1, 0.2, 0.3)
    mask_seeds: tuple = (42, 43, 44)
    clean_budget_pp: float = 1.0
    final_seeds: tuple = (42, 43, 44)
    final_mask_seeds: tuple = (100042, 100043, 100044)
    final_outage_seed: int = 20261114


@dataclass(frozen=True)
class Dataset:
    scans: np.ndarray
    truth: np.ndarray
    labels: tuple
    aps: tuple
    groups: np.ndarray

    @classmethod
    def read(cls, path: Path, labels=None, aps=None):
        frame = pd.read_csv(path, usecols=lambda name: name in LOCATION or name.startswith("WAP"))
        missing = set(LOCATION) - set(frame)
        if missing or frame.empty or frame.isna().any().any():
            raise ValueError(f"{path}: empty data, missing columns {sorted(missing)}, or missing fields")
        columns = tuple(name for name in frame if name.startswith("WAP"))
        if not columns or (aps is not None and set(columns) != set(aps)):
            raise ValueError(f"{path}: the WAP columns do not match the training schema")
        columns = tuple(aps) if aps is not None else columns
        label_text = frame["BUILDINGID"].astype(str) + "_" + frame["FLOOR"].astype(str)
        classes = tuple(sorted(label_text.unique())) if labels is None else tuple(labels)
        truth = pd.Categorical(label_text, categories=classes).codes
        if np.any(truth < 0) or len(classes) < 2:
            raise ValueError(f"{path}: missing training classes or unknown building-floor label")
        values = frame.loc[:, list(columns)].to_numpy()
        if not np.all((values == UNDETECTED) | ((values >= -110) & (values <= 0))):
            raise ValueError(f"{path}: unexpected signal values")
        return cls(
            values.astype(np.int16), truth.astype(np.int16), classes, columns,
            frame.groupby(LOCATION, sort=True).ngroup().to_numpy(),
        )


def grouped_folds(data, protocol):
    splitter = StratifiedGroupKFold(
        n_splits=protocol.folds, shuffle=True, random_state=protocol.split_seed,
    )
    folds = list(splitter.split(data.scans, data.truth, data.groups))
    for fold, (train, validation) in enumerate(folds, 1):
        if np.intersect1d(data.groups[train], data.groups[validation]).size:
            raise ValueError(f"Fold {fold} shares collection locations")
        if any(np.unique(data.truth[sample]).size != len(data.labels) for sample in (train, validation)):
            raise ValueError(f"Fold {fold} does not cover all building-floor classes")
    validation_rows = np.concatenate([validation for _, validation in folds])
    np.testing.assert_array_equal(np.sort(validation_rows), np.arange(len(data.truth)))
    return folds


def encode_missing(scans):
    return np.where(scans == UNDETECTED, MISSING_RSSI, scans)


def augment_scans(scans, scan_probability, signal_probability, seed):
    rng = np.random.default_rng(seed)
    selected = rng.random(len(scans)) < scan_probability
    mask = rng.random(scans.shape) < signal_probability
    return np.where(selected[:, None] & mask, UNDETECTED, scans)


@dataclass(frozen=True)
class Scenario:
    fault: str
    k: int
    repeat: int
    columns: tuple
    lost: np.ndarray


def outage_scenarios(training_scans, evaluation_scans, aps, protocol, seed):
    counts = (training_scans != UNDETECTED).sum(axis=0)
    available = np.flatnonzero(counts)
    top = sorted(available.tolist(), key=lambda col: (-counts[col], aps[col]))
    if len(top) < max(protocol.outage_sizes):
        raise ValueError("The training fold has too few detected APs for the outage sizes")
    visible = evaluation_scans != UNDETECTED
    scenarios = [Scenario("clean", 0, 0, (), np.zeros(len(evaluation_scans), np.int16))]
    for k in protocol.outage_sizes:
        rng = np.random.default_rng(seed)
        for repeat in range(1, protocol.outage_repeats + 1):
            columns = tuple(rng.choice(available, size=k, replace=False).tolist())
            scenarios.append(Scenario("random", k, repeat, columns, visible[:, columns].sum(axis=1)))
        columns = tuple(top[:k])
        scenarios.append(Scenario("common", k, 0, columns, visible[:, columns].sum(axis=1)))
    return scenarios


def outage_metrics(truth, clean_prediction, prediction, lost, class_count):
    before = clean_prediction == truth
    after = prediction == truth
    affected = lost > 0
    if np.any(clean_prediction[~affected] != prediction[~affected]):
        raise ValueError("An unchanged input produced a different prediction")
    n = len(truth)
    affected_n = int(affected.sum())
    clean_correct = int(before.sum())
    correct = int(after.sum())
    affected_clean_correct = int(before[affected].sum())
    affected_correct = int(after[affected].sum())
    confusion = np.bincount(
        truth.astype(np.int64) * class_count + prediction, minlength=class_count**2,
    ).reshape(class_count, class_count)
    totals = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1_by_class = np.divide(
        2 * np.diag(confusion), totals, out=np.zeros(class_count), where=totals != 0,
    )
    return {
        "n": n, "correct": correct, "clean_correct": clean_correct, "accuracy": correct / n,
        "macro_f1": float(f1_by_class.mean()),
        "accuracy_drop_pp": 100 * (clean_correct - correct) / n,
        "affected_n": affected_n, "affected_fraction": affected_n / n,
        "signals_lost": int(lost.sum()), "mean_lost": float(lost.mean()),
        "affected_clean_correct": affected_clean_correct, "affected_correct": affected_correct,
        "affected_drop_pp": (
            100 * (affected_clean_correct - affected_correct) / affected_n if affected_n else np.nan
        ),
        "new_errors": int(np.count_nonzero(before & ~after)),
        "recovered": int(np.count_nonzero(~before & after)),
    }


def fit_model(name, parameter, scans, truth, protocol, jobs, scaler=None, seed=None):
    rssi = encode_missing(scans)
    if name == "RF":
        model = RandomForestClassifier(
            n_estimators=protocol.trees, min_samples_leaf=int(parameter), max_features="sqrt",
            bootstrap=True, max_depth=None, n_jobs=jobs, random_state=seed,
        )
        return model.fit(rssi, truth)
    if name != "LR":
        raise ValueError(f"Unknown model {name}")
    model = LogisticRegression(C=float(parameter), solver="lbfgs", max_iter=protocol.max_iter)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        try:
            return model.fit(scaler.transform(rssi), truth)
        except ConvergenceWarning as error:
            raise RuntimeError(f"LR C={parameter} exceeded {protocol.max_iter} iterations") from error


def lr_parameters(model):
    if len(model.classes_) == 2:
        return np.vstack([np.zeros(model.coef_.shape[1]), model.coef_[0]]), np.r_[0, model.intercept_]
    return model.coef_, model.intercept_


def predict_lr_scenarios(model, scaler, scaled_clean, scenarios):
    """Only the selected AP terms of a linear score change during a fault."""
    weights, intercept = lr_parameters(model)
    clean_scores = scaled_clean @ weights.T + intercept
    clean = model.classes_[(clean_scores[:, 1] > 0).astype(int)] if len(model.classes_) == 2 else (
        model.classes_[clean_scores.argmax(axis=1)]
    )
    results = np.repeat(clean[None, :], len(scenarios), axis=0)
    missing_scaled = (MISSING_RSSI - scaler.mean_) / scaler.scale_
    for row, scenario in enumerate(scenarios[1:], 1):
        affected = np.flatnonzero(scenario.lost)
        columns = list(scenario.columns)
        change = missing_scaled[columns] - scaled_clean[np.ix_(affected, columns)]
        scores = clean_scores[affected] + change @ weights[:, columns].T
        results[row, affected] = model.classes_[scores.argmax(axis=1)]
    return results


class ForestInputs:
    """Prepare one matrix of fault-affected scans to reuse across RF models."""

    def __init__(self, encoded_clean, scenarios):
        self.clean = encoded_clean.astype(np.float32)
        self.rows = [np.flatnonzero(scenario.lost) for scenario in scenarios[1:]]
        self.ends = np.r_[0, np.cumsum([len(rows) for rows in self.rows])]
        self.masked = np.empty((int(self.ends[-1]), self.clean.shape[1]), dtype=np.float32)
        for i, (scenario, rows) in enumerate(zip(scenarios[1:], self.rows)):
            batch = self.masked[self.ends[i]:self.ends[i + 1]]
            batch[:] = self.clean[rows]
            batch[:, scenario.columns] = MISSING_RSSI

    def predict(self, model):
        clean = model.predict(self.clean)
        results = np.repeat(clean[None, :], 1 + len(self.rows), axis=0)
        if len(self.masked):
            predictions = model.predict(self.masked)
            for i, rows in enumerate(self.rows):
                results[i + 1, rows] = predictions[self.ends[i]:self.ends[i + 1]]
        return results


def margin_contributions(weights, scale, before_rssi, after_rssi, true_class, rival_class):
    return (weights[true_class] - weights[rival_class]) * (after_rssi - before_rssi) / scale


def choose_augmentation(summary, clean_budget_pp):
    clean = summary.loc[summary.fault == "clean", ["model", "p", "accuracy"]].rename(
        columns={"accuracy": "clean_accuracy"},
    )
    fault = (
        summary.loc[summary.fault != "clean"].groupby(["model", "p"], as_index=False).accuracy.mean()
        .rename(columns={"accuracy": "fault_accuracy"})
    )
    baseline = clean.loc[clean.p == 0].set_index("model").clean_accuracy
    table = clean.merge(fault, on=["model", "p"], validate="one_to_one")
    table["clean_cost_pp"] = 100 * (table.model.map(baseline) - table.clean_accuracy)
    table["fault_gain_pp"] = 100 * (
        table.fault_accuracy - table.model.map(table.loc[table.p == 0].set_index("model").fault_accuracy)
    )
    table["eligible"] = table.clean_cost_pp <= clean_budget_pp + 1e-10
    ordered = table.loc[table.eligible].sort_values(["fault_accuracy", "p"], ascending=[False, True])
    chosen = {str(row.model): float(row.p) for row in ordered.drop_duplicates("model").itertuples()}
    table["selected"] = table.p.eq(table.model.map(chosen))
    return chosen, table.sort_values(["model", "p"]).reset_index(drop=True)
