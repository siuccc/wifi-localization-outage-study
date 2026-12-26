# Experiments and course concepts

The project asks how AP outages affect two established classifiers, why errors occur, and which conclusions transfer from development to official testing.

| Experiment | Procedure | Machine-learning concepts | Saved evidence |
|---|---|---|---|
| E1 — clean baselines | Five grouped folds; LR C = .01/.1/1/10/100, RF leaf size = 1/5/10; select by clean validation accuracy | Leakage, validation design, scaling, capacity and selection | baseline_cv.csv, baseline_summary.csv, fold_checks.csv |
| E2 — AP outages | Shared random/common masks at k = 5/10/20; 20 random AP sets per size | Distribution shift, paired comparisons, robustness | outage_masks.csv, outage_runs.csv, outage_summary.csv |
| E3 — error mechanisms | Affected/unaffected decomposition, class recalls, common-5 count-matched control, LR margins and RF leaves | Conditional evaluation, feature dependence, linear scores, nonlinear rules and ensembles | matched_deletions.csv, loss_dose.csv, case_contributions.csv, error_cases.csv |
| E4 — LR regularization | Compare clean training/validation accuracy, clean log loss, coefficient norm and 20-AP outage accuracy across C | L2 shrinkage, overfitting, sensitivity and differing selection objectives | regularization_curve.csv, regularization_runs.csv |
| E5 — masking augmentation | Select scans with q = .5; independently mask observed entries at p = .1/.2/.3; three mask seeds | Data augmentation, corruption distributions, clean/fault trade-offs | augmentation_cv.csv, augmentation_paired.csv, augmentation_masks.csv |
| E6 — official evaluation | Refit frozen parameters on all 19,937 scans; evaluate 1,111 official scans; RF seeds 42/43/44 | Held-out generalization, transfer of conclusions, uncertainty and limitations | results/final/ plus development selection.json |

E1–E5 outputs live in [results/development](../results/development/); E6 outputs live in [results/final](../results/final/).

## Important controls

- Split by the exact building/floor/longitude/latitude group, not by individual scans.
- Fit the LR scaler and AP detection ranking only on each fitting partition.
- Use the same evaluation scans and AP masks for both models.
- Count only originally visible APs when measuring actual signal loss.
- Keep the original training-row count and clean-fitted scaler in augmentation experiments.
- Select augmentation by the equal-weight mean of six outage scenarios with clean loss no greater than 1 pp. Both models select p = 0.
- Distinguish the 20-AP-set standard deviation from fold variation and model-seed variation. None is automatically a population confidence interval.
- E6 evaluates the chosen configuration only. It does not independently test all regularization or augmentation candidates.

## Interpretation to present

1. Clean development accuracy is similar, but official clean accuracy is lower.
2. Common-AP outages can damage fewer scans more severely than random outages.
3. Frequency of AP detection is different from feature importance.
4. LR margin changes can be decomposed exactly; RF tree diversity can still be defeated by a shared missing-signal pattern.
5. Training masking benefits severe outages locally while losing under the chosen average objective.
6. RF's higher overall official accuracy coexists with a larger mean common-20 drop.

The [completed presentation](../presentation/README.md) contains 14 timed main slides, 6 hidden backups, and English speaker notes with Chinese explanation cues. The earlier [10-minute outline](../results/final/最终展示图表与讲述重点.md) remains as a record of the original figure plan.

A targeted future experiment would compare independent training masks with globally shared AP masks at matched visible-signal deletion levels. It has not been run and is not presented as an established result.
