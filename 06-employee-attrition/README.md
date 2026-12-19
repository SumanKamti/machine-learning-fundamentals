[Machine Learning Fundamentals](../README.md) / Project 06

# Estimating employee attrition rates

Can the selected employee attributes explain variation in `Attrition_rate`? This continuous target calls for regression. A linear baseline tests whether more flexible trees reduce error.

## Data and method

The HackerEarth practice files contain 7,000 labeled and 3,000 unlabeled rows. The notebook checks missing values, distributions and numeric correlations. It selects education, service time, time since promotion, growth, travel, post level and five coded fields (`VAR1`, `VAR3`, `VAR5`, `VAR6`, `VAR7`). The files do not explain those codes.

The main split uses 5,600 training and 1,400 test rows (seed 52). The training mean fills the 144 missing service times across both partitions. Employee IDs are excluded from training.

## Holdout results

| Regressor | RMSE | R² |
| --- | ---: | ---: |
| Linear regression | 0.1865 | −0.0004 |
| Decision tree | 0.2452 | −0.7304 |
| Random forest | 0.1920 | −0.0606 |

All three models had higher squared error than predicting the holdout mean. The app demonstrates the forest for study only. These results do not support employee decisions.

The [linear exercise](employee-baseline.ipynb) keeps complete rows and uses a different 55% holdout (seed 1). It scored RMSE 0.1808 and R² −0.0060. It then predicts each unlabeled row separately. Those 3,000 estimates cannot be evaluated without labels.

**Data caution.** The notebooks read only the model inputs and training target. Leave employee IDs and unrelated personal fields out of local extracts.

![Numeric correlations including the attrition rate in the last row](analysis.png)

## Run locally

Follow the [environment setup](../README.md#run-locally). The [data](../DATA.md) downloads automatically. Open [attrition.ipynb](attrition.ipynb) in JupyterLab and run all cells. The app trains the random forest on launch. You can run it independently from the repository root.

```powershell
python -m streamlit run 06-employee-attrition/app.py
```

<details>
<summary>View the Streamlit app</summary>

![Estimating employee attrition rates in Streamlit](app.png)

</details>
