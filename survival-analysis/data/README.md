# Input data

Supply the following CSV files locally before running the scripts. No raw coursework or patient-level data are distributed in this repository.

| File | Required columns | Original analysis |
| --- | --- | --- |
| `cwdat.csv` | `T` (positive follow-up time), `Delta` (1 = event, 0 = right-censored) | 200 observations; coursework-provided data |
| `aids.csv` | `days`, `cens` (1 = event, 0 = right-censored), `age`, `cd40`, `arms` (0–3) | 2,139 ACTG 175 observations |

Obtain the coursework data through the appropriate course access; the first dataset is not redistributed here.

The ACTG 175 dataset used in the report was obtained from the [Stanford MSE 125 clinical trial data repository](https://github.com/stanford-mse-125/book/tree/main/data/clinical-trial). The source file is named [ACTG175.csv](https://github.com/stanford-mse-125/book/blob/main/data/clinical-trial/ACTG175.csv). Use an authorised copy and either rename it locally to `aids.csv` or pass its path with `--data`.

The scripts read only the columns listed above. Data files are excluded from Git.
