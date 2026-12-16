import pandas as pd
import json
import urllib.request

columns = [
    "unit_number", "time_in_cycles",
    "op_setting_1", "op_setting_2", "op_setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4",
    "sensor_5", "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_10", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16",
    "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21"
]

# Read NASA test dataset
df = pd.read_csv(
    "data/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Select engine 3

engine_data = df[df["unit_number"] == 3].copy()
engine_data = engine_data.rename(columns={"time_in_cycles": "cycle"})

# Prepare API request
payload = {
    "data": engine_data.to_dict(orient="records")
}

request = urllib.request.Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

# Send request
with urllib.request.urlopen(request) as response:
    result = json.loads(response.read().decode())

print("API RESPONSE:")
print(result)