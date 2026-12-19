[Machine Learning Fundamentals](../README.md) / Project 01

# Estimating sales from advertising budgets

How closely can three media budgets explain sales? Multiple linear regression gives a separate slope for each channel, making it easy to inspect the fitted relationship.

## Data and method

`Advertising.csv` contains 200 observations with TV, radio and newspaper spending and the target `sales`. There are no missing values. The notebook excludes the row number and uses box plots and correlations to inspect the distributions.

The split uses 160 training and 40 test rows (seed 123). Newspaper values above the training 99th percentile are replaced with the training median. This rule changes only the newspaper field.

## Holdout results

The [model comparison](compare-regressors.ipynb) uses the same preprocessing and test rows.

| Regressor | RMSE | R² |
| --- | ---: | ---: |
| Linear regression | 1.4844 | 0.9288 |
| Decision tree | 1.6526 | 0.9118 |
| Random forest | 1.6449 | 0.9126 |

Linear regression had the smallest error on this split. The sample is small, and the observed relationships cannot establish the effect of changing a budget.

![Correlations between media budgets and sales](analysis.png)

## Run locally

Follow the [environment setup](../README.md#run-locally). The [data](../DATA.md) downloads automatically. Open [sales.ipynb](sales.ipynb) in JupyterLab and run all cells. The app trains the linear model and calculates the newspaper cutoff on launch. You can run it independently from the repository root.

```powershell
python -m streamlit run 01-linear-regression/app.py
```

<details>
<summary>View the Streamlit app</summary>

![Estimating sales from advertising budgets in Streamlit](app.png)

</details>
