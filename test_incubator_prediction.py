from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent

# Load trained model
saved = joblib.load(BASE_DIR / "incubator_model_v3.joblib")
model = saved["model"]

# Load dataset
temp = pd.read_excel(
    BASE_DIR / "4 Incubator temperature and incubator humidity infant.xlsx",
    sheet_name="Incubator temperature infant "
).iloc[:96]

hum = pd.read_excel(
    BASE_DIR / "4 Incubator temperature and incubator humidity infant.xlsx",
    sheet_name="Incubator humidity infant"
).iloc[:96]

# Select a test case
row_index = 0
hour = 8

temp_case = temp.iloc[row_index]
hum_case = hum.iloc[row_index]

previous_hour = hour - 4
next_hour = hour + 4

# Prepare input
temp_previous = temp_case[
    f"Incubator temperature {previous_hour}h"
]

temp_current = temp_case[
    f"Incubator temperature {hour}h"
]

hum_previous = hum_case[
    f"Incubator humidity {previous_hour}h"
]

hum_current = hum_case[
    f"Incubator humidity {hour}h"
]

input_data = pd.DataFrame([{
    "Incubator Type": str(temp_case["Incubator type"]),
    "Current Hour": hour,
    "Temperature Previous": temp_previous,
    "Temperature Current": temp_current,
    "Temperature Change": temp_current - temp_previous,
    "Humidity Previous": hum_previous,
    "Humidity Current": hum_current,
    "Humidity Change": hum_current - hum_previous
}])

# Predict
prediction = model.predict(input_data)

actual_temp = temp_case[
    f"Incubator temperature {next_hour}h"
]

actual_hum = hum_case[
    f"Incubator humidity {next_hour}h"
]

print("\n===== Incubator Prediction Test =====")

print("Study ID:", temp_case["Study ID"])

print("Prediction time:", f"{next_hour}h")

print("\nTemperature")
print("Predicted:", round(prediction[0][0], 3))
print("Actual:", actual_temp)

print("\nHumidity")
print("Predicted:", round(prediction[0][1], 3))
print("Actual:", actual_hum)
print("\n===== Raw Dataset Check =====")

print("Temperature Previous:", temp_previous)
print("Temperature Current:", temp_current)
print("Temperature Actual:", actual_temp)

print("Humidity Previous:", hum_previous)
print("Humidity Current:", hum_current)
print("Humidity Actual:", actual_hum)

print("Incubator Type:", temp_case["Incubator type"])