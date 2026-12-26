# Verified reference notes

Seven references were imported programmatically from Crossref, the UCI repository, or JMLR. The raw exports, exact URLs, and normalization notes are retained in `sources.json`.

## uji2014

UJIIndoorLoc introduced a public WLAN fingerprint database spanning multiple buildings and floors, collected with more than 20 users and 25 devices.

Primary source: https://indoorloc.uji.es/

Use limitation: Use actual CSV counts (19,937 training and 1,111 validation); the 21,049 total appearing in historical documentation differs from the released files.

## uci2014

The official UCI repository distributes the UJIIndoorLoc training and validation CSV files and assigns the dataset DOI 10.24432/C5MS59.

Primary source: https://archive.ics.uci.edu/dataset/310/ujiindoorloc

Use limitation: The official BibTeX author field uses commas between authors and omits some letters; author separators and surname spelling are normalized using the UCI APA citation and original-paper metadata, with initials retained.

## breiman2001

Random forests aggregate randomized decision-tree predictors, with random feature selection contributing diversity among trees.

Primary source: https://link.springer.com/article/10.1023/A:1010933404324

Use limitation: Do not infer guaranteed robustness to AP outages from the general random-forest method.

## sklearn2011

Scikit-learn provides a common Python interface for supervised and unsupervised machine-learning algorithms.

Primary source: https://jmlr.org/papers/v12/pedregosa11a.html

Use limitation: Cite this for the software library; report the actually installed version separately from the 2011 publication date.

## dropout2014

Neural-network dropout randomly removes units and their connections during training to reduce overfitting.

Primary source: https://jmlr.org/papers/v15/srivastava14a.html

Use limitation: Our independently masked RSSI inputs and Random Forest augmentation are only conceptually related to random omission; they are not neural dropout, a proved equivalent regularizer, or a claimed novel method.

## gorak2018

Gorak and Luckner detect missing access points and update a Random Forest localization model by changing the set of AP features used for training.

Primary source: https://www.mdpi.com/1424-8220/18/11/3595

Use limitation: Their adaptive detection and model rebuilding differ from our simulated independent cell masking; do not imply reproduction or direct performance comparability.

## li2024

A case study of UJIIndoorLoc examines detected AP properties, labels, and record composition and identifies dataset limitations relevant to evaluation.

Primary source: https://www.mdpi.com/1424-8220/24/12/3827

Use limitation: This source confirms 21,048 released records (19,937 training plus 1,111 validation), 520 AP columns, and the importance of representing missing RSSI values appropriately.

## Scope of the outage simulation

Evaluation uses global AP-column masking shared by all evaluation scans. Training augmentation uses independent masking of observed entries within selected scans. Both are simulations; neither measures performance during a real infrastructure outage. The missing-AP literature motivates the problem, while its adaptive methods and evaluations differ from this project.
