# Report figure captions

## fig01_official_outage

Official held-out building-floor accuracy under random (a) and most-common (b) AP failures. The zero-failure point is clean evaluation. Random failures average 20 shared AP sets; error bars are one sample standard deviation across AP sets after averaging RF predictions' accuracy across three model seeds. RF curves are means over seeds 42, 43, and 44; LR is deterministic. Common-AP curves show descriptive point estimates without error bars. All conditions use the same 1,111 official test scans.

## fig02_drop_reversal

Accuracy drops relative to each model's clean baseline at k=20. Development estimates aggregate five held-out location folds (19,937 scans); official estimates use 1,111 test scans. RF has the smaller common-20 drop during development (6.60 versus 8.75 pp), whereas LR has the smaller drop on the official set (6.03 versus 6.45 pp). This reversal concerns the drop, not absolute accuracy; RF remains more accurate on the official set. Bars are descriptive point estimates and do not show uncertainty.

## fig03_concentrated_damage

Where common-20 failures cause damage on the official test. (a) Accuracy drop within groups defined by the number of observed signals removed; counts denote distinct test scans. Saved exact-count summaries are combined using scan-count weights. Zero-loss scans are unchanged. (b) Clean-to-outage recall drop for every building-floor class; shading identifies building 2. RF metrics average three model seeds. These are descriptive conditional summaries, without confidence intervals; dose groups differ in class composition and do not establish a causal dose response.

## fig04_regularization

LR regularization on five development location folds. (a) Clean and outage validation accuracy, with bands showing one standard deviation across folds; the dotted curve is mean training accuracy. Random/common curves use k=20. (b) Mean coefficient L2 norm. Dashed vertical lines mark the saved selection C=0.1. Means are scan-count weighted as stored; fold SDs describe variation across the five folds, not uncertainty on the official test. Lower C corresponds to stronger regularization.

## fig05_augmentation

Development accuracy changes from training-time masking, relative to p=0 within each evaluation scenario. R and C denote random and most-common failures, respectively; numbers denote failed AP counts. The reference row is exactly zero. Cells show saved scan-weighted means across five location folds, with augmented models averaged across three mask seeds and random scenarios averaged across 20 outage sets. RF improves under common-20 masking, but the saved average over all six outage conditions decreases for every nonzero p; the clean-accuracy-constrained selection therefore retains p=0 for both models. No uncertainty is encoded in this heatmap.

## fig06_margin_case

Exact additive LR margin decomposition for a saved development error case (fold 1, training-data row 736; selected C=0.1). Under the common-5 outage, four observed AP signals are removed. The clean logit margin between true class 2:3 and predicted rival 2:4 is +0.056; the four saved contributions sum to −0.123, producing an outage margin of −0.066. Blue contributions increase the margin and orange contributions decrease it. Intermediate bars are an algebraic accumulation in the displayed order, not separately evaluated outages. The example illustrates a mechanism and does not estimate its prevalence.
