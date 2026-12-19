# Local data setup

[Back to the projects](README.md)

The notebooks include aggregate results from the original runs. You can read them without any data files. To rerun a project, place an authorized CSV in the same folder as its notebook. The source files, course handouts, profiling reports and trained models are excluded from this distribution.

The original copies did not include verifiable redistribution terms. Obtain data from its owner or course provider under terms that permit your intended use. Compatible records with different values or row order will produce different scores.

## Input files

| Project | Local filename | Required fields |
| --- | --- | --- |
| [01](01-linear-regression/) | `Advertising.csv` | Five columns in order, starting with a row number, then `TV`, `radio`, `newspaper`, `sales` |
| [02](02-logistic-regression/) and [05](05-titanic-prediction/) | `titanic_train.csv` in each folder | `Survived`, `Pclass`, `Sex`, `Age`, `Fare`, `Embarked`. Project 02 also needs `SibSp` and `Parch`. |
| [03](03-decision-tree/) | `daily_weather.csv` | `number`, the nine morning readings below and `relative_humidity_3pm` |
| [04](04-random-forest/) | `bank_1.csv` | The 17 campaign columns below |
| [06](06-employee-attrition/) | `[Dataset]_Module11_Train_(Employee).csv` | The eleven inputs below plus `Attrition_rate` |
| [06](06-employee-attrition/) linear exercise only | `[Dataset]_Module11_Test_(Employee).csv` | The same eleven inputs without a target |

**Weather** uses `air_pressure_9am`, `air_temp_9am`, `avg_wind_direction_9am`, `avg_wind_speed_9am`, `max_wind_direction_9am`, `max_wind_speed_9am`, `rain_accumulation_9am`, `rain_duration_9am` and `relative_humidity_9am`.

**Bank marketing** uses `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome` and `deposit`. Use `yes` and `no` for binary fields. Both workflows drop `duration` before training.

**Employee attrition** uses `VAR7`, `VAR6`, `VAR5`, `VAR1`, `VAR3`, `growth_rate`, `Time_of_service`, `Time_since_promotion`, `Travel_Rate`, `Post_Level` and `Education_Level`.

## Handling records

Use only the listed fields. Leave out personal identifiers, passenger names, ticket numbers and employee IDs. Keep real records and individual predictions local. Before sharing notebook changes, inspect saved outputs, charts and screenshots for individual records or identifying details. Git ignore rules do not remove files from earlier commits.
