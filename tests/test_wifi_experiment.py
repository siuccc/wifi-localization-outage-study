import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from wifi_experiment import (
    Dataset,
    Protocol,
    augment_scans,
    choose_augmentation,
    encode_missing,
    fit_model,
    grouped_folds,
    margin_contributions,
    outage_metrics,
    outage_scenarios,
    predict_lr_scenarios,
)


class ExperimentTest(unittest.TestCase):
    def test_location_groups_are_held_out_together(self):
        groups = np.repeat(np.arange(20), 3)
        labels = groups % 2
        data = Dataset(np.empty((60, 0)), labels, ("0_0", "0_1"), (), groups)
        folds = grouped_folds(data, Protocol())
        seen = []
        for train, validation in folds:
            self.assertFalse(np.intersect1d(groups[train], groups[validation]).size)
            self.assertEqual(set(labels[validation]), {0, 1})
            seen.extend(validation)
        self.assertEqual(sorted(seen), list(range(60)))

    def test_global_fault_picks_training_hotspots_and_counts_only_visible_signals(self):
        train = np.array([[-40, 100, -65], [-50, 100, 100], [-60, 100, 100]])
        val = np.array([[-60, -70, 100], [100, -50, -70], [-80, 100, -70]])
        protocol = Protocol(outage_sizes=(1,), outage_repeats=4)
        bank = outage_scenarios(train, val, ("WAP001", "WAP002", "WAP003"), protocol, 42)
        common = next(s for s in bank if s.fault == "common")
        self.assertEqual(common.columns, (0,))
        np.testing.assert_array_equal(common.lost, [1, 0, 1])
        self.assertTrue(all(1 not in scenario.columns for scenario in bank))
        self.assertEqual(len(bank), 6)

    def test_augmentation_keeps_one_version_of_each_training_scan(self):
        source = np.array([[-55, 100], [-90, -80], [100, 100]], dtype=np.int16)
        original = source.copy()
        fully_masked = augment_scans(source, scan_probability=1, signal_probability=1, seed=7)
        np.testing.assert_array_equal(fully_masked, np.full((3, 2), 100))
        np.testing.assert_array_equal(source, original)
        np.testing.assert_array_equal(augment_scans(source, 1, 0, 7), source)
        np.testing.assert_array_equal(encode_missing(source), [[-55, -110], [-90, -80], [-110, -110]])

    def test_affected_only_and_total_accuracy_use_paired_predictions(self):
        truth = np.array([0, 1, 1, 0])
        clean = np.array([0, 1, 0, 0])
        outage = np.array([1, 1, 0, 0])
        result = outage_metrics(truth, clean, outage, np.array([2, 1, 0, 0]), 2)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["affected_fraction"], 0.5)
        self.assertEqual(result["accuracy_drop_pp"], 25)
        self.assertEqual(result["affected_drop_pp"], 50)
        self.assertEqual(result["new_errors"], 1)
        self.assertEqual(result["recovered"], 0)

    def test_score_decomposition_respects_feature_scale_and_preexisting_absence(self):
        before = np.array([-80, -110, -65])
        after = np.array([-110, -110, -65])
        weights = np.array([[0.6, 0.1, 0.2], [-0.4, -0.9, 0.2]])
        result = margin_contributions(weights, np.array([10, 20, 1]), before, after, 0, 1)
        np.testing.assert_allclose(result, [-3.0, 0, 0])

    def test_lr_fault_prediction_matches_explicit_masking(self):
        rng = np.random.default_rng(71)
        scans = rng.integers(-99, -65, (90, 5), dtype=np.int16)
        truth = np.tile([1, 3, 8], 30)
        scans[np.arange(90), np.searchsorted([1, 3, 8], truth)] = -39
        scans[rng.random(scans.shape) < .25] = 100
        scaler = StandardScaler().fit(encode_missing(scans))
        protocol = Protocol(outage_sizes=(1, 2), outage_repeats=2)
        scenarios = outage_scenarios(
            scans, scans, tuple(f"WAP{i:03d}" for i in range(5)), protocol, 42,
        )
        with threadpool_limits(limits=1, user_api="blas"):
            model = fit_model("LR", .1, scans, truth, protocol, 1, scaler=scaler)
            predictions = predict_lr_scenarios(
                model, scaler, scaler.transform(encode_missing(scans)), scenarios,
            )
        for scenario, prediction in zip(scenarios, predictions):
            masked = scans.copy()
            masked[:, scenario.columns] = 100
            np.testing.assert_array_equal(prediction, model.predict(scaler.transform(encode_missing(masked))))

    def test_augmentation_rule_rejects_large_clean_cost_and_breaks_ties_by_small_p(self):
        rows = []
        for p, clean, fault in [(0, .98, .9), (.1, .97, .92), (.2, .977, .92), (.3, .969, .95)]:
            rows.append(("LR", p, "clean", 0, clean))
            for kind in ("random", "common"):
                for k in (5, 10, 20):
                    rows.append(("LR", p, kind, k, fault))
        selected, table = choose_augmentation(
            pd.DataFrame(rows, columns=["model", "p", "fault", "k", "accuracy"]),
            clean_budget_pp=1,
        )
        self.assertEqual(selected, {"LR": .1})
        self.assertFalse(table.loc[table.p == .3, "eligible"].item())


if __name__ == "__main__":
    unittest.main()
