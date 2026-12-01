
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. Paths and Dataset
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

EXCEL_FILE = BASE_DIR / "4 Incubator temperature and incubator humidity infant.xlsx"


temp = pd.read_excel(
    EXCEL_FILE,
    sheet_name="Incubator temperature infant "
).iloc[:96]

hum = pd.read_excel(
    EXCEL_FILE,
    sheet_name="Incubator humidity infant"
).iloc[:96]


data = pd.merge(
    temp,
    hum,
    on="Study ID",
    suffixes=("_temp", "_hum")
)


assert (
    data["Incubator type_temp"] ==
    data["Incubator type_hum"]
).all()


# ==========================================
# 2. Feature Engineering
# ==========================================

rows = []

for _, case in data.iterrows():

    for hour in range(8, 48, 4):

        previous_hour = hour - 4
        next_hour = hour + 4

        temp_previous = case[
            f"Incubator temperature {previous_hour}h"
        ]

        temp_current = case[
            f"Incubator temperature {hour}h"
        ]

        hum_previous = case[
            f"Incubator humidity {previous_hour}h"
        ]

        hum_current = case[
            f"Incubator humidity {hour}h"
        ]

        rows.append({

            "Study ID": case["Study ID"],

            "Incubator Type": str(
                case["Incubator type_temp"]
            ),

            "Current Hour": hour,

            "Temperature Previous": temp_previous,

            "Temperature Current": temp_current,

            "Temperature Change":
                temp_current - temp_previous,

            "Humidity Previous": hum_previous,

            "Humidity Current": hum_current,

            "Humidity Change":
                hum_current - hum_previous,

            "Temperature Next": case[
                f"Incubator temperature {next_hour}h"
            ],

            "Humidity Next": case[
                f"Incubator humidity {next_hour}h"
            ]
        })


ml_data = pd.DataFrame(rows)


# ==========================================
# 3. Features and Targets
# ==========================================

feature_columns = [

    "Incubator Type",

    "Current Hour",

    "Temperature Previous",

    "Temperature Current",

    "Temperature Change",

    "Humidity Previous",

    "Humidity Current",

    "Humidity Change"
]


target_columns = [
    "Temperature Next",
    "Humidity Next"
]


X = ml_data[feature_columns]

y = ml_data[target_columns]

groups = ml_data["Study ID"]


# ==========================================
# 4. Train / Test Split
# ==========================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)


train_idx, test_idx = next(
    splitter.split(X, y, groups)
)


X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]


# ==========================================
# 5. Preprocessing
# ==========================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "type",
            OneHotEncoder(handle_unknown="ignore"),
            ["Incubator Type"]
        )

    ],

    remainder="passthrough"
)


# ==========================================
# 6. Models
# ==========================================

models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42
    ),

    "Ridge Regression": Pipeline([

        ("scaler", StandardScaler()),

        ("regressor", MultiOutputRegressor(
            Ridge(alpha=1.0)
        ))

    ])

}


# ==========================================
# 7. Training and Evaluation
# ==========================================

results = {}

best_model = None
best_score = float("inf")
best_name = None


for name, regressor in models.items():

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    if name == "Ridge Regression":

        model = regressor

    else:

        model = Pipeline([

            ("preprocessor", preprocessor),

            ("regressor", regressor)

        ])


    model.fit(X_train, y_train)

    predictions = model.predict(X_test)


    model_results = {}


    for i, target in enumerate(target_columns):

        mae = mean_absolute_error(
            y_test.iloc[:, i],
            predictions[:, i]
        )

        rmse = mean_squared_error(
            y_test.iloc[:, i],
            predictions[:, i]
        ) ** 0.5


        current_column = (
            "Temperature Current"
            if i == 0
            else "Humidity Current"
        )


        baseline_mae = mean_absolute_error(
            y_test.iloc[:, i],
            X_test[current_column]
        )


        model_results[target] = {
            "MAE": mae,
            "RMSE": rmse,
            "Baseline MAE": baseline_mae
        }


        print(f"\n{target}")

        print("Model MAE:", round(mae, 3))

        print("Model RMSE:", round(rmse, 3))

        print("Baseline MAE:", round(baseline_mae, 3))


    # Average normalized MAE for model comparison
    temp_mae = model_results["Temperature Next"]["MAE"]
    hum_mae = model_results["Humidity Next"]["MAE"]

    score = (
        temp_mae / y_test["Temperature Next"].std()
        +
        hum_mae / y_test["Humidity Next"].std()
    ) / 2


    results[name] = {
        "model": model,
        "metrics": model_results,
        "score": score
    }


    print("\nComparison Score:", round(score, 4))


    if score < best_score:

        best_score = score
        best_model = model
        best_name = name


# ==========================================
# 8. Best Model
# ==========================================

print("\n" + "=" * 45)

print("BEST MODEL:", best_name)

print("=" * 45)


# ==========================================
# 9. Save Best Model
# ==========================================

joblib.dump(

    {
        "model": best_model,

        "features": feature_columns,

        "targets": target_columns,

        "model_name": best_name

    },

    BASE_DIR / "incubator_model_v3.joblib"

)


print("\nModel saved successfully!")

print("Training cases:", groups.iloc[train_idx].nunique())

print("Testing cases:", groups.iloc[test_idx].nunique())

print("Training examples:", len(train_idx))

print("Testing examples:", len(test_idx))
