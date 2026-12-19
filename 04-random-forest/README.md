[Machine Learning Fundamentals](../README.md) / Project 04

# Predicting term deposit subscriptions

Which campaign records correspond to a subscription? A random forest combines decision trees to capture interactions between client characteristics and contact history.

## Data and method

`bank_1.csv` has 11,162 records. The target `deposit` contains 5,289 yes and 5,873 no responses. The notebook checks missing values and class counts. It uses customer, account, loan and campaign fields and excludes final call duration to avoid using information unavailable before the call ends.

The notebook maps yes/no values to 1/0 and aligns category indicators to the training columns. Logistic regression also uses standardized features. All classifiers use 8,929 training and 2,233 test rows (seed 2).

## Holdout results

| Classifier | Accuracy |
| --- | ---: |
| Logistic regression | 70.89% |
| Decision tree | 63.10% |
| Random forest, 350 trees | 73.89% |

The forest led on this split. The notebook also reports precision and recall for a separate default forest. Campaign counts and contact timing still require care if the goal is to score clients before any outreach.

![Accuracy of the three classifiers without call duration](analysis.png)

## Run locally

Provide the [local input files](../DATA.md) and follow the [environment setup](../README.md#run-locally). From the repository root, open [deposits.ipynb](deposits.ipynb) in JupyterLab and run all cells. The app trains independently on a 70/30 split (seed 0). It preserves the separate regression exercise on the 0/1 target and reports RMSE and R². Its scores are not calibrated probabilities.

```powershell
python -m streamlit run 04-random-forest/app.py
```

<details>
<summary>View the Streamlit app</summary>

![Predicting term deposit subscriptions in Streamlit](app.png)

</details>
