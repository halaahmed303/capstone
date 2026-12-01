import pandas as pd

file = "4 Incubator temperature and incubator humidity infant.xlsx"

temp = pd.read_excel(
    file,
    sheet_name="Incubator temperature infant "
).iloc[:96]

hum = pd.read_excel(
    file,
    sheet_name="Incubator humidity infant"
).iloc[:96]

merged = pd.merge(
    temp,
    hum,
    on="Study ID",
    how="inner",
    suffixes=("_temp", "_hum")
)

print("Merged shape:", merged.shape)
print("\nMissing values:")
print(merged.isnull().sum())

print("\nIncubator types after merging:")
print(merged["Incubator type_temp"].value_counts())

print("\nFirst 5 Study IDs:")
print(merged["Study ID"].head().tolist())

print("\nNumber of matched cases:", len(merged))