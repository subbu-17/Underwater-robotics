import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import streamlit as st
import tensorflow as tf
import os

# Function to train the model
def train_model():
    # Load dataset
    df = pd.read_csv("augmented_underwater_dataset.csv")

    # Clean column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "")

    # Remove redundant 'depth_m' column
    df = df.drop(columns=['depth_m'])

    # Categorical columns list
    categorical_columns = [
        "transmissionmethod", "region", "seafloortype", "thermocline",
        "surfacerequired", "usecase", "securityclassification",
        "power_level", "urgency_level"
    ]

    # Normalize categorical string columns
    def normalize_column(col):
        return col.str.strip().str.lower().str.replace(" ", "")

    for col in categorical_columns:
        df[col] = normalize_column(df[col])

    # Features and target split
    X = df.drop(columns=['algorithm_name'])
    y = df['algorithm_name']

    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()

    # Create preprocessing pipeline
    preprocessor = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ("scaler", StandardScaler(), numerical_cols)
    ])

    # Fit and transform features
    X_processed = preprocessor.fit_transform(X)

    # Encode target variable
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y)

    # Apply SMOTE to balance classes
    smote = SMOTE(random_state=42)
    X_processed_resampled, y_encoded_resampled = smote.fit_resample(X_processed, y_encoded)

    # Convert target to categorical
    num_classes = len(np.unique(y_encoded_resampled))
    y_cat = to_categorical(y_encoded_resampled, num_classes)

    # Compute class weights
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_encoded_resampled), y=y_encoded_resampled)
    class_weights_dict = dict(enumerate(class_weights))

    # K-fold cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    accuracies = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_processed_resampled)):
        st.write(f"Training fold {fold + 1}/5...")
        X_train, X_val = X_processed_resampled[train_idx], X_processed_resampled[val_idx]
        y_train, y_val = y_cat[train_idx], y_cat[val_idx]

        # Build ANN model
        model = Sequential()
        model.add(Dense(128, input_dim=X_train.shape[1], activation='relu'))
        model.add(Dropout(0.3))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(32, activation='relu'))
        model.add(Dense(num_classes, activation='softmax'))

        # Compile model
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        # Early stopping
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        # Train model
        model.fit(X_train, y_train, epochs=100, batch_size=32,
                  validation_data=(X_val, y_val), class_weight=class_weights_dict,
                  callbacks=[early_stopping], verbose=0)

        # Evaluate model
        loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
        accuracies.append(accuracy)
        st.write(f"Fold {fold + 1} Accuracy: {accuracy:.4f}")

    st.write(f"Mean Cross-Validation Accuracy: {np.mean(accuracies):.4f}")

    # Train final model on full resampled dataset
    model = Sequential()
    model.add(Dense(128, input_dim=X_processed_resampled.shape[1], activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_processed_resampled, y_cat, epochs=100, batch_size=32,
              validation_split=0.2, class_weight=class_weights_dict,
              callbacks=[early_stopping], verbose=0)

    # Save everything
    joblib.dump(preprocessor, "preprocessor.pkl")
    joblib.dump(target_encoder, "target_encoder.pkl")
    model.save("annmodel.keras")

# Streamlit UI
def main():
    st.title("Underwater Algorithm Predictor")
    st.write("Enter the parameters to predict the best algorithm for underwater communication.")

    # Input form with unique key
    with st.form(key="predict_form_unique"):
        transmission_method = st.selectbox("Transmission Method", ["Cable", "ELF/VLF", "Satellite", "Acoustic"])
        region = st.selectbox("Region", ["Deep Ocean", "Coastal", "Arctic", "Temperate", "Tropical"])
        depth = st.number_input("Depth (m)", min_value=0.0, step=1.0)
        water_temp = st.number_input("Water Temperature (°C)", min_value=-2.0, max_value=40.0, step=0.1)
        salinity = st.number_input("Salinity (ppt)", min_value=0.0, max_value=40.0, step=0.1)
        current_speed = st.number_input("Current Speed (m/s)", min_value=0.0, max_value=2.0, step=0.01)
        seafloor_type = st.selectbox("Seafloor Type", ["Trench", "Rocky", "Sandy", "Ridge", "Muddy"])
        thermocline = st.selectbox("Thermocline", ["Yes", "No"])
        available_bandwidth = st.number_input("Available Bandwidth (kHz)", min_value=0.0, step=0.1)
        operating_frequency = st.number_input("Operating Frequency (kHz)", min_value=0.0, step=0.1)
        bandwidth_variability = st.selectbox("Bandwidth Variability", ["Stable", "Moderate", "High"])
        surface_required = st.selectbox("Surface Required", ["Yes", "No"])
        use_case = st.selectbox("Use Case", ["Routine Message", "Stealth Command", "Data Upload", "Emergency"])
        security_classification = st.selectbox("Security Classification", ["High", "Medium", "Low"])
        data_size = st.number_input("Data Size (bytes)", min_value=0, step=1)
        bandwidth_kbps = st.number_input("Bandwidth (kbps)", min_value=0.0, step=0.1)
        latency_ms = st.number_input("Latency (ms)", min_value=0, step=1)
        snr_db = st.number_input("SNR (dB)", min_value=0.0, step=0.1)
        power_level = st.selectbox("Power Level", ["low", "medium", "high"])
        urgency_level = st.selectbox("Urgency Level", ["low", "medium", "high"])

        submitted = st.form_submit_button("Predict")

        if submitted:
            with st.spinner("Predicting..."):
                try:
                    # Prepare input data
                    input_data = {
                        "transmissionmethod": transmission_method.lower(),
                        "region": region.lower(),
                        "depth(m)": depth,
                        "watertemp(°c)": water_temp,
                        "salinity(ppt)": salinity,
                        "currentspeed(m/s)": current_speed,
                        "seafloortype": seafloor_type.lower(),
                        "thermocline": thermocline.lower(),
                        "availablebandwidth(khz)": available_bandwidth,
                        "operatingfrequency(khz)": operating_frequency,
                        "bandwidthvariability": bandwidth_variability.lower(),
                        "surfacerequired": surface_required.lower(),
                        "usecase": use_case.lower().replace(" ", ""),
                        "securityclassification": security_classification.lower(),
                        "datasize(bytes)": data_size,
                        "bandwidth_kbps": bandwidth_kbps,
                        "latency_ms": latency_ms,
                        "snr_db": snr_db,
                        "power_level": power_level.lower(),
                        "urgency_level": urgency_level.lower()
                    }

                    # Convert to DataFrame
                    input_df = pd.DataFrame([input_data])

                    # Load preprocessor and model
                    preprocessor = joblib.load("preprocessor.pkl")
                    target_encoder = joblib.load("target_encoder.pkl")
                    model = tf.keras.models.load_model("annmodel.keras")

                    # Preprocess input
                    input_processed = preprocessor.transform(input_df)

                    # Predict
                    prediction = model.predict(input_processed)
                    predicted_class = np.argmax(prediction, axis=1)
                    predicted_algorithm = target_encoder.inverse_transform(predicted_class)[0]
                    confidence = np.max(prediction[0])

                    st.success(f"Predicted Algorithm: {predicted_algorithm} (Confidence: {confidence:.2%})")
                except Exception as e:
                    st.error(f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    # Prevent multiple runs in Streamlit's hot-reload
    if not st.session_state.get("model_trained", False):
        if not os.path.exists("annmodel.keras"):
            st.write("Training model...")
            train_model()
            st.session_state.model_trained = True
    main()