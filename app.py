
import streamlit as st
import pandas as pd
import requests

# Page configuration
st.set_page_config(
    page_title="NASA RUL Predictor",
    page_icon="✈️",
    layout="centered"
)

# Application title
st.title("NASA Turbofan Engine RUL Predictor")

st.write(
    "Upload NASA engine sensor data in TXT format "
    "to predict the Remaining Useful Life (RUL)."
)

# Upload TXT file
uploaded_file = st.file_uploader(
    "Upload NASA dataset",
    type=["txt"]
)

if uploaded_file is not None:

    # Define column names
    column_names = (
        ['engine_id', 'cycle'] +
        [f'op_setting_{i}' for i in range(1, 4)] +
        [f'sensor_{i}' for i in range(1, 22)]
    )

    # Read the TXT file
    data = pd.read_csv(
        uploaded_file,
        sep=r'\s+',
        header=None,
        names=column_names
    )

    # Validate number of columns
    if data.shape[1] != 26:
        st.error("Invalid dataset! Expected 26 columns.")
        st.stop()

    # Check for missing values
    missing_values = data.isnull().sum().sum()

    if missing_values > 0:
        st.error(
            f"Dataset contains {missing_values} missing values."
        )
        st.stop()
    else:
        st.success("No missing values found!")
        st.success("Dataset uploaded and read successfully!")

    # Check for duplicate engine-cycle records
    duplicate_rows = data.duplicated(
        subset=["engine_id", "cycle"]
    ).sum()

    if duplicate_rows > 0:
        st.error(
            f"Dataset contains {duplicate_rows} duplicate records."
        )
        st.stop()
    else:
        st.success("No duplicate engine-cycle records found!")

    # Check required sensor columns
    from predict import sensor_columns

    missing_sensors = [
        col for col in sensor_columns
        if col not in data.columns
    ]

    if missing_sensors:
        st.error(f"Missing required sensors: {missing_sensors}")
        st.stop()
    else:
        st.success("All required sensor columns are available!")

    # Check whether all dataset values are numeric
    numeric_data = data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    invalid_values = numeric_data.isnull().sum().sum()

    if invalid_values > 0:
        st.error(
            f"Dataset contains {invalid_values} non-numeric values."
        )
        st.stop()
    else:
        st.success("All dataset values are numeric!")

    # Display first five rows
    st.write("Dataset preview:")
    st.dataframe(data.head())

    # Display dataset dimensions
    st.write("Dataset shape:", data.shape)

    # Count unique engines
    engine_ids = sorted(data["engine_id"].unique())

    st.subheader("Engine Information")
    st.write("Number of engines:", len(engine_ids))

    # Let user select an engine
    selected_engine = st.selectbox(
        "Select Engine ID",
        engine_ids
    )

    # Extract selected engine's data
    engine_data = data[
        data["engine_id"] == selected_engine
    ]

    # Display observed cycles
    st.write("Selected Engine:", selected_engine)
    st.write("Observed Cycles:", len(engine_data))

    # Check whether enough cycles are available
    if len(engine_data) < 50:
        st.warning(
            "This engine has fewer than 50 cycles. "
            "Please select another engine."
        )
    else:
        st.success(
            "Enough cycle data available for prediction!"
        )

        # Predict RUL through FastAPI
        if st.button("Predict RUL"):

            api_url = "http://127.0.0.1:8000/predict"

            engine_data_api = engine_data.copy()

            engine_data_api = engine_data_api.rename(
                columns={"cycle": "time_in_cycles"}
            )

            payload = {
                "data": engine_data.to_dict(orient="records")
            }

            try:
                response = requests.post(
                    api_url,
                    json=payload,
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()
                predicted_rul = result["predicted_rul"]

                st.subheader("Prediction Result")

                st.metric(
                    label="Predicted Remaining Useful Life",
                    value=f"{predicted_rul:.2f} cycles"
                )

            except requests.exceptions.RequestException as e:
                st.error(f"API connection failed: {e}")
