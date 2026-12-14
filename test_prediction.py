import pandas as pd
from predict import predict_rul

# Load NASA test dataset
column_names = (
    ['engine_id', 'cycle'] +
    [f'op_setting_{i}' for i in range(1, 4)] +
    [f'sensor_{i}' for i in range(1, 22)]
)

test_data = pd.read_csv(
    'data/test_FD001.txt',
    sep=r'\s+',
    header=None,
    names=column_names
)

# Select engine 3
engine_data = test_data[
    test_data['engine_id'] == 3
]

# Predict RUL
predicted_rul = predict_rul(engine_data)

print("Engine ID:", 3)
print("Number of observed cycles:", len(engine_data))
print("Predicted RUL:", predicted_rul)