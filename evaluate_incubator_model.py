
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent

# Load saved model
saved = joblib.load(BASE_DIR / "incubator_model_v3.joblib")
model = saved["model"]

# Load datasets
temp = pd.read_excel(
    BASE_DIR / "4 Incubator temperature and incubator humidity infant.xlsx",
    sheet_name="Incubator temperature infant "
).iloc[:96]

hum = pd.read_excel(
    BASE_DIR / "4 Incubator temperature and incubator humidity infant.xlsx",
    sheet_name="Incubator humidity infant"
).iloc[:96]

data = pd.merge(
    temp, hum,
    on="Study ID",
    suffixes=("_temp", "_hum")
)

# Build dataset
rows = []

for _, case in data.iterrows():

    for hour in range(8, 48, 4):

        prev = hour - 4
        nxt = hour + 4

        tp = case[f"Incubator temperature {prev}h"]
        tc = case[f"Incubator temperature {hour}h"]

        hp = case[f"Incubator humidity {prev}h"]
        hc = case[f"Incubator humidity {hour}h"]

        rows.append({
            "Study ID": case["Study ID"],
            "Incubator Type": str(case["Incubator type_temp"]),
            "Current Hour": hour,
            "Temperature Previous": tp,
            "Temperature Current": tc,
            "Temperature Change": tc - tp,
            "Humidity Previous": hp,
            "Humidity Current": hc,
            "Humidity Change": hc - hp,
            "Temperature Next": case[f"Incubator temperature {nxt}h"],
            "Humidity Next": case[f"Incubator humidity {nxt}h"]
        })

ml_data = pd.DataFrame(rows)

features = saved["features"]
targets = saved["targets"]

X = ml_data[features]
y = ml_data[targets]
groups = ml_data["Study ID"]

# Recreate the exact same split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

# Predict all test examples
predictions = model.predict(X_test)

# Overall evaluation
print("\n========== FINAL TEST RESULTS ==========")

for i, target in enumerate(targets):

    actual = y_test.iloc[:, i]
    predicted = predictions[:, i]

    mae = mean_absolute_error(actual, predicted)

    rmse = mean_squared_error(
        actual, predicted
    ) ** 0.5

    current_column = (
        "Temperature Current"
        if i == 0
        else "Humidity Current"
    )

    baseline_mae = mean_absolute_error(
        actual,
        X_test[current_column]
    )

    print(f"\n{target}")
    print("Model MAE:", round(mae, 3))
    print("Model RMSE:", round(rmse, 3))
    print("Baseline MAE:", round(baseline_mae, 3))

# Detailed predictions
results = X_test[["Incubator Type", "Current Hour"]].copy()

results["Study ID"] = groups.iloc[test_idx].values

results["Actual Temperature"] = y_test.iloc[:, 0].values
results["Predicted Temperature"] = predictions[:, 0]

results["Actual Humidity"] = y_test.iloc[:, 1].values
results["Predicted Humidity"] = predictions[:, 1]

results["Temperature Error"] = abs(
    results["Actual Temperature"] -
    results["Predicted Temperature"]
)

results["Humidity Error"] = abs(
    results["Actual Humidity"] -
    results["Predicted Humidity"]
)

print("\n========== CASE-BY-CASE RESULTS ==========")

print(results.round(3).to_string(index=False))

# Save results
results.to_csv(
    BASE_DIR / "incubator_test_results.csv",
    index=False
)

print("\nResults saved to incubator_test_results.csv")
print("Testing cases:", groups.iloc[test_idx].nunique())
print("Testing examples:", len(test_idx))