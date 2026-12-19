[Machine Learning Fundamentals](../README.md) / Project 03

# Estimating afternoon humidity from morning weather

Can readings around 9 am predict relative humidity at 3 pm? A regression tree learns threshold rules and makes the first few decisions visible.

## Data and method

[daily_weather.csv](daily_weather.csv) has 1,095 daily rows. Nine morning inputs cover pressure, temperature, average and gust wind direction and speed, rain accumulation, rain duration and humidity. The target is `relative_humidity_3pm`. See the [measurement descriptions](weather-fields.jpg).

The notebook inspects ranges and missing readings, drops the row number and divides the observations into 876 training and 219 test rows (seed 2). Training medians fill missing sensor values.

## Tree complexity

| Tree setting | Training R² | Holdout R² |
| --- | ---: | ---: |
| Unrestricted | 1.0000 | 0.6920 |
| Maximum depth 4 | 0.8552 | 0.7819 |
| Minimum split size 10 | 0.9596 | 0.7379 |

The depth-four tree had the highest holdout R². Its first split uses morning humidity. A random split cannot establish how well the model forecasts a later season.

![First three levels of the depth-four regression tree](analysis.png)

## Run locally

Follow the [environment setup](../README.md#run-locally). From the repository root, open [humidity.ipynb](humidity.ipynb) in JupyterLab and run all cells. The app loads the depth-four tree from `humidity.joblib`.

```powershell
python -m streamlit run 03-decision-tree/app.py
```

<details>
<summary>View the Streamlit app</summary>

![Estimating afternoon humidity from morning weather in Streamlit](app.png)

</details>
