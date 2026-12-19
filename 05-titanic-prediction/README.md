[Machine Learning Fundamentals](../README.md) / Project 05

# Comparing Titanic survival classifiers

How do a linear boundary, a single tree and a forest compare on the same five passenger features?

## Data and method

`titanic_train.csv` contains 891 passengers. The model predicts `Survived` from passenger class, sex, age, fare and boarding port. The notebook checks missing values and plots training distributions and correlations.

The split matches [Project 02](../02-logistic-regression/) with 712 training rows and 179 test rows (seed 12). The training median age and most frequent port fill gaps. Male and female map to 0 and 1. Cherbourg, Queenstown and Southampton map to 0, 1 and 2. These port codes impose an arbitrary order, which can affect the models.

## Holdout results

| Classifier | Correct | Accuracy |
| --- | ---: | ---: |
| Logistic regression | 137/179 | 76.54% |
| Decision tree | 143/179 | 79.89% |
| Random forest | 142/179 | 79.33% |

One passenger separates the two tree models. A single split gives little evidence of a consistent advantage. The notebook includes class-level reports for all three models.

![Training correlations for the five features and survival](analysis.png)

## Run locally

Provide the [local input files](../DATA.md) and follow the [environment setup](../README.md#run-locally). From the repository root, open [survival-comparison.ipynb](survival-comparison.ipynb) in JupyterLab and run all cells. The app retains the original random forest choice and loads `survival-comparison.joblib`.

```powershell
python -m streamlit run 05-titanic-prediction/app.py
```

<details>
<summary>View the Streamlit app</summary>

![Comparing Titanic survival classifiers in Streamlit](app.png)

</details>
