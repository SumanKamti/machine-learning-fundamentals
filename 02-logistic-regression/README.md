[Machine Learning Fundamentals](../README.md) / Project 02

# Titanic survival with logistic regression

Can passenger details and family size help classify survival? Logistic regression provides a simple baseline for a binary outcome.

## Data and method

Seaborn’s `titanic.csv` contains 891 passengers. The target `survived` has 342 positive and 549 negative examples. The notebook checks missing values and passenger class counts, using only the selected inputs and target. The loader excludes the derived `alive` column to prevent target leakage.

Family size equals siblings or spouses plus parents or children plus the passenger. The model also uses age, fare, class, sex and boarding port. After splitting 712 training and 179 test rows (seed 12), the notebook fills missing ages with 28 and missing ports with Southampton, both learned from training rows. Indicator encoding produces eight inputs.

## Holdout results

**146 of 179 predictions were correct (81.56%).** Of 79 survivors, the model identified 57 and missed 22. Survivor precision was 0.84, recall 0.72 and F1 0.78.

Relatives may appear on both sides of the random split. [Project 05](../05-titanic-prediction/) uses the same passengers but omits family size and changes the category encoding.

![Confusion matrix with 89 correct negative and 57 correct positive predictions](analysis.png)

## Run locally

Follow the [environment setup](../README.md#run-locally). The [data](../DATA.md) downloads automatically. Open [survival-logistic.ipynb](survival-logistic.ipynb) in JupyterLab and run all cells. The app trains logistic regression on launch. You can run it independently from the repository root.

```powershell
python -m streamlit run 02-logistic-regression/app.py
```

<details>
<summary>View the Streamlit app</summary>

![Titanic survival with logistic regression in Streamlit](app.png)

</details>
