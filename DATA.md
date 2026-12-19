# Dataset sources and downloads

[Back to the projects](README.md)

Each app and notebook calls [portfolio_data.py](portfolio_data.py) on first use. It downloads the required data over HTTPS and checks the CSV contents against the tested version. The two Titanic projects share a cache. No API keys or manual downloads were needed in testing.

To prepare **all six projects** for offline use, run this once from the repository root after installing the [requirements](requirements.txt).

```powershell
python portfolio_data.py
```

| Project | Source | Data used |
| --- | --- | --- |
| [01](01-linear-regression/) | James, Witten, Hastie and Tibshirani, [An Introduction to Statistical Learning](https://www.statlearning.com/resources-second-edition) | `Advertising.csv` · 200 rows. The loader names the index column and normalizes header case. |
| [02](02-logistic-regression/) and [05](05-titanic-prediction/) | [Seaborn Titanic example](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv) | 891 rows. Select only the target and passenger features used by these projects. The derived `alive` column would reveal the answer. |
| [03](03-decision-tree/) | San Diego Supercomputer Center, [Big Data course weather observations](https://github.com/scil-sdsc/coursera/blob/master/big-data-4/daily_weather.csv) | `daily_weather.csv` · 1,095 days. The row number is excluded from training. |
| [04](04-random-forest/) | Moro, Rita and Cortez (2014), [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), UCI Machine Learning Repository · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | The 4,521-row `bank.csv` sample from `bank.zip`. Rename `y` to `deposit` and omit call duration from training. |
| [06](06-employee-attrition/) | HackerEarth competition data via [blurredmachine on Kaggle](https://www.kaggle.com/datasets/blurredmachine/hackerearth-employee-attrition) | 7,000 labeled and 3,000 unlabeled rows. The archive is processed in memory. Only the eleven model inputs and available target are cached. |

## Cache and reuse

The local `.data/` folder is ignored by Git. Keep it and any trained models private. The downloads are provided by third parties under their respective terms. Public download access alone does not establish redistribution rights. The Kaggle listing credits HackerEarth and specifies a custom license. No source datasets are bundled here.

If a file is missing or damaged, the loader downloads it again. If a provider changes the data or returns a login page, the loader stops. Check the source link above and retry with internet access. Review any upstream revision and rerun the comparisons before changing the expected checksums.
