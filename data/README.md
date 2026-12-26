# UJIIndoorLoc data

Download the official [UCI UJIIndoorLoc archive](https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip), described on the [dataset page](https://archive.ics.uci.edu/dataset/310/ujiindoorloc).

Extract these two files into this directory:

```text
data/
  trainingData.csv
  validationData.csv
```

The archive may contain a parent directory named `UJIndoorLoc`; copy the two CSV files themselves here. Preserve their original bytes.

| File | Rows | SHA-256 |
|---|---:|---|
| trainingData.csv | 19,937 | `45ca0128bd12019c976bb4793e407c979c82995d7a5940ab7288620247905168` |
| validationData.csv | 1,111 | `5f90c536648cd657b2c516d20c4e0968d4003279ea6bd5d5d5322d3f1e8905c0` |

The scripts use the 520 WAP columns and jointly predict BUILDINGID and FLOOR. Raw RSSI value 100 denotes an undetected AP. The dataset's `validationData.csv` is reserved as the official final test in this project.

Dataset citation: Torres-Sospedra et al. (2014), UJIIndoorLoc, UCI Machine Learning Repository, DOI [10.24432/C5MS59](https://doi.org/10.24432/C5MS59). The dataset is distributed under **CC BY 4.0**. Raw CSV data are excluded from this Git repository.
