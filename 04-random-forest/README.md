[Machine Learning Fundamentals](../README.md) / Project 04

# Predicting term deposit subscriptions

Which campaign records correspond to a subscription? A random forest combines decision trees to capture interactions between client characteristics and contact history.

## Data and method

The [UCI Bank Marketing sample](../DATA.md) has 4,521 records. The loader renames `y` to `deposit`. There are 521 yes and 4,000 no responses. The notebook checks missing values and class counts. It uses customer, account, loan and campaign fields and excludes final call duration to avoid using information unavailable before the call ends.

The notebook maps yes/no values to 1/0 and aligns category indicators to the training columns. Logistic regression also uses standardized features. All classifiers use 3,616 training and 905 test rows (seed 2).

## Holdout results

| Classifier | Accuracy | Subscriber recall |
| --- | ---: | ---: |
| Always predict no | 89.94% | 0.00% |
| Logistic regression | 91.05% | 18.68% |
| Decision tree | 85.64% | 23.08% |
| Random forest, 350 trees | 90.61% | 16.48% |

The forest identified only 15 of 91 subscribers. Logistic regression had the highest accuracy, while the decision tree found the most subscribers. The notebook also reports a separate default forest before the comparison.

![Accuracy and subscriber recall without call duration](analysis.png)

## Run locally

Follow the [environment setup](../README.md#run-locally). The [data](../DATA.md) downloads automatically. Open [deposits.ipynb](deposits.ipynb) in JupyterLab and run all cells. The app trains independently on a 70/30 split (seed 0). It preserves the separate regression exercise on the 0/1 target and reports RMSE and R². Its scores are not calibrated probabilities.

```powershell
python -m streamlit run 04-random-forest/app.py
```

<details>
<summary>View the Streamlit app</summary>

![Predicting term deposit subscriptions in Streamlit](app.png)

</details>
