# Machine Learning Fundamentals

![Python 3.11](https://img.shields.io/badge/Python-3.11-356A96) ![scikit-learn 1.7.2](https://img.shields.io/badge/scikit--learn-1.7.2-995318)

Six supervised learning projects built with Python. Each project includes a worked notebook, a local Streamlit app and a short account of what the model learned, where it made errors and how to reproduce the results.

## Projects and results

| Project | Dataset | Prediction target | Model shown | Holdout result |
| --- | --- | --- | --- | --- |
| [01 · Advertising sales](01-linear-regression/) | Advertising · 200 rows | Sales | Multiple linear regression | RMSE 1.4844 · R² 0.9288 |
| [02 · Titanic survival](02-logistic-regression/) | Titanic · 891 passengers | Survival | Logistic regression with family size | 81.56% accuracy |
| [03 · Afternoon humidity](03-decision-tree/) | Daily weather · 1,095 days | Relative humidity at 3 pm | Depth-four regression tree | R² 0.7819 |
| [04 · Term deposits](04-random-forest/) | Bank marketing · 11,162 records | Subscription | Random forest classifier | 73.89% accuracy |
| [05 · Titanic model comparison](05-titanic-prediction/) | Titanic · 891 passengers | Survival | Decision tree / random forest | 79.89% / 79.33% accuracy |
| [06 · Employee attrition](06-employee-attrition/) | Employee training data · 7,000 rows | Attrition rate | Linear regression / random forest | R² −0.0004 / −0.0606 |

These are notebook results on single 20% holdouts. Compare models within the same task and split. The Titanic projects use the same 179 test passengers, but their features and encodings differ. The bank app explores regression separately.

## How the notebooks work

```mermaid
flowchart LR
    A[Inspect data] --> B[Select features and target]
    B --> C[Split rows]
    C --> D[Fit preprocessing on training rows]
    D --> E[Train models]
    E --> F[Evaluate on held-out rows]
    F --> G[Inspect errors and limitations]
```

| Task | Output | How to read the metrics |
| --- | --- | --- |
| Regression | A number, such as sales or humidity | Lower RMSE means smaller errors in target units. Negative R² means the holdout mean would give lower squared error. |
| Classification | A label, such as survived or did not survive | Accuracy counts correct labels. Recall shows the share of actual positives found. |

### What I learned

- **Feature availability matters.** A bank agent cannot know the final call duration when deciding whom to contact.
- **More depth can hurt.** The unrestricted weather tree reached training R² of 1.0 but scored below the depth-four tree on unseen rows.
- **A baseline can expose weak signal.** The employee forest made larger errors than linear regression, and neither beat the holdout mean.

## Run locally

The notebooks use pandas and NumPy for data preparation, Matplotlib and seaborn for plots, and scikit-learn for modeling. JupyterLab runs the notebooks. Streamlit runs the demos.

You can review the results without downloading data. To run a project, follow the [local data setup](DATA.md) first. Then use Python 3.11 and PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyterlab
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. Open a project’s main notebook in JupyterLab and run all cells in order. The optional grid searches are off by default.

For example, run [sales.ipynb](01-linear-regression/sales.ipynb), then start its app in a second terminal from the repository root.

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run 01-linear-regression/app.py
```

Projects 01, 02, 03, 05 and 06 save a local `.joblib` file. Use only models you trained yourself. Project 04 trains in the app.

## Repository structure

```text
01-linear-regression/     sales.ipynb · compare-regressors.ipynb
02-logistic-regression/   survival-logistic.ipynb
03-decision-tree/         humidity.ipynb
04-random-forest/         deposits.ipynb
05-titanic-prediction/    survival-comparison.ipynb
06-employee-attrition/    attrition.ipynb · employee-baseline.ipynb
requirements.txt          Shared Python dependencies
```

Each folder also contains its README, figures, app and a requirements file that references the [shared dependencies](requirements.txt).

## Data and reuse

This portfolio shares code, aggregate evaluation results and figures. The original datasets and third-party teaching materials are excluded because redistribution terms could not be verified. See [required inputs and privacy guidance](DATA.md).

## Author

[Suman Kamti](https://github.com/SumanKamti)
