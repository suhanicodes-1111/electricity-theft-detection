import pandas as pd

# Load dataset
data = pd.read_csv(
    "data/household_power_consumption.txt",
    sep=";",
    na_values="?"
)

print(data.head())

# Clean data
data = data.dropna()

print("Cleaned dataset shape:", data.shape)

# Convert power column
data["Global_active_power"] = data["Global_active_power"].astype(float)

# Graph
import matplotlib.pyplot as plt
import seaborn as sns

sns.histplot(data["Global_active_power"], bins=50)

plt.title("Electricity Consumption Distribution")
plt.xlabel("Power Consumption (kW)")
plt.ylabel("Frequency")

plt.show()

# ------------------------
# ANOMALY DETECTION
# ------------------------

from sklearn.ensemble import IsolationForest

model = IsolationForest(contamination=0.01)

data["anomaly"] = model.fit_predict(data[["Global_active_power"]])

print(data["anomaly"].value_counts())
# -----------------------------
# GRAPH (FAST VERSION)
# -----------------------------

import matplotlib.pyplot as plt
import seaborn as sns

sample = data.sample(5000)

sns.scatterplot(
    x=sample.index,
    y=sample["Global_active_power"],
    hue=sample["anomaly"]
)

plt.title("Electricity Theft / Wastage Detection")

plt.show()