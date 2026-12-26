# Wi-Fi Localization under Access Point Outages

A Fall 2026 DS4023 Machine Learning group project on **how and why logistic regression and random forests behave differently when Wi-Fi access points disappear**.

本项目用 Wi-Fi 信号预测楼栋和楼层，通过故障实验、误判机制、正则化与训练遮蔽，展示对机器学习算法和评估方法的理解。

[Final report (PDF)](report/Final_Report.pdf) · [LaTeX source](report/README.md) · [Experiment plan](docs/EXPERIMENTS.md)

![Official test accuracy under AP outages](report_assets/fig01_official_outage.png)

## Main findings

On the 1,111 official UJIIndoorLoc test scans, random forest (RF) has higher aggregate accuracy in every tested scenario. Under the largest common-AP outage, however, its **mean drop from its own clean accuracy is larger** than logistic regression's (LR). Higher remaining accuracy and lower sensitivity are different claims.

| Official test condition | LR accuracy | RF accuracy | LR drop (pp) | RF drop (pp) |
|---|---:|---:|---:|---:|
| Clean | 89.47% | 90.97% | 0.00 | 0.00 |
| Random 5 APs | 89.30% | 90.80% | 0.17 | 0.17 |
| Random 10 APs | 89.03% | 90.64% | 0.44 | 0.33 |
| Random 20 APs | 88.18% | 90.16% | 1.29 | 0.81 |
| Common 5 APs | 89.47% | 90.37% | 0.00 | 0.60 |
| Common 10 APs | 86.32% | 88.60% | 3.15 | 2.37 |
| Common 20 APs | 83.44% | 84.52% | 6.03 | 6.45 |

Random conditions average 20 shared AP sets. RF official metrics average three separate training seeds (42, 43, 44); they are not predictions from a combined forest. “Common” means highest detection frequency in the fitting data, not highest model importance.

- Common-20 affects **35.19%** of official scans, compared with **47.02%** for random-20, but removes more visible signals per affected scan (**5.08 vs 1.35**).
- On the **391 scans actually affected by common-20**, outage accuracy is **74.42% for LR and 73.57% for RF**. Overall RF accuracy retains an advantage from the larger unaffected group.
- Development masking helps RF under severe common-AP outages but lowers the predefined six-scenario average. Both final models therefore use **p = 0**.
- The report connects errors to an exact LR score-margin decomposition and observed RF tree-path changes. It separates these observations from untested explanations.

See the [development analysis](results/development/开发验证分析.md) and [official test analysis](results/final/官方测试分析.md) for the complete reasoning and caveats.

## Evaluation design

- **Data:** 19,937 training scans, 1,111 official test scans, 520 RSSI features, 13 joint building–floor classes.
- **Development:** five-fold StratifiedGroupKFold over 933 exact building/floor/coordinate groups. Each fold fits preprocessing and AP ranking using its fitting partition only.
- **Models:** L2 multinomial LR, selected C = 0.1; RF with 200 bootstrap trees and selected minimum leaf size 1.
- **Outages:** the same AP set is removed from every evaluation scan. Sizes are 5, 10, and 20; random sets are sampled from APs observed in the fitting data (465 in full training).
- **Metrics:** joint accuracy, macro-F1, class recall, paired error transitions, and damage on affected scans.
- **Final evaluation:** configurations are frozen before official testing. Regularization and positive-p masking comparisons remain development-only findings.

## Reproduce

Use Python **3.11** (the recorded runs used 3.11.9). Install the pinned packages, then download the two UCI files as described in [data/README.md](data/README.md).

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run development experiments into a **new** directory:

```bash
python run_experiments.py dev --output results/development_replay
python plot_results.py results/development_replay
```

Reproduce E6 using the archived development selection:

```bash
python run_experiments.py final --selection results/development/selection.json --test-data data/validationData.csv --output results/final_replay
python plot_results.py results/final_replay
python prepare_presentation.py --final results/final_replay
```

To use a newly generated development selection instead, change the selection path to its output directory. Add `--jobs 1` if the environment restricts multiprocessing. Commands require an output directory that does not already exist.

Chinese presentation figures require an installed supported font: Noto Sans CJK SC, Microsoft YaHei, PingFang SC, or SimHei. The training/evaluation pipeline and English report figures do not require a Chinese font.

Generate the report figures directly from the archived CSV results, without training:

```bash
python prepare_report_figures.py
```

The English report uses the official CVPR author kit. See [report/README.md](report/README.md) for pdfLaTeX and Overleaf instructions.

## Repository map

| Path | Contents |
|---|---|
| `wifi_experiment.py` | Preprocessing, classifiers, outage masks, metrics and diagnostics |
| `run_experiments.py` | E1–E5 development pipeline and frozen E6 evaluation |
| `tests/` | Seven tests for grouping, masks, metrics and model diagnostics |
| `results/development/` | Frozen selection, fold records, CSV metrics, predictions and analysis |
| `results/final/` | Official test metrics, predictions, seed sensitivity and presentation outline |
| `plot_results.py` / `prepare_presentation.py` | Experiment and presentation graphics |
| `prepare_report_figures.py` / `report_assets/` | Six English vector figures, plotted values and source mappings |
| `report/` | Report PDF and editable LaTeX |
| `report_references/` | Verified bibliography and citation-source records |
| `docs/` | Experiment map and public-export provenance |

The raw UCI CSV files are not stored in Git. Saved prediction archives are included so the reported metrics can be audited without retraining.

## Integrity and interpretation

Numerical CSV results and NPZ predictions are preserved byte-for-byte from the completed experiments. Public copies of three JSON metadata files replace machine-specific dataset paths with repository-relative paths. This changes the bytes of `selection.json`; the historical E6 hash is preserved, and [docs/publication_manifest.json](docs/publication_manifest.json) records both original and public hashes. Model parameters and numerical outcomes are unchanged.

The official test has already been examined. Further model development should use development data and reserve new evaluation data. Simulated AP deletion does not establish behavior during a real infrastructure outage. Differences among time, phone, location and class composition cannot be causally separated with this one split.

**Project team:** Zhixiong Zhang, Zhuohang Zhou, Jinteng Zhou, and Ling Dai.

## Sources

[UJIIndoorLoc dataset](https://archive.ics.uci.edu/dataset/310/ujiindoorloc) · [CVPR author kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2027-v1) · [Third-party attribution](THIRD_PARTY.md)
