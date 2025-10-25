import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
import joblib
import os


class LSTMPredictor:
    def __init__(self, sequence_length=20, n_features=4, prediction_steps=10):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.prediction_steps = prediction_steps
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False

    def build_model(self):
        model = Sequential([
            LSTM(64, activation='relu', return_sequences=True, input_shape=(self.sequence_length, self.n_features)),
            Dropout(0.2),
            LSTM(32, activation='relu', return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(self.n_features * self.prediction_steps)
        ])

        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        self.model = model
        return model

    def create_sequences(self, data, target_data=None):
        X = []
        y = []

        for i in range(len(data) - self.sequence_length - self.prediction_steps + 1):
            X.append(data[i:i + self.sequence_length])
            if target_data is not None:
                y.append(target_data[i + self.sequence_length:i + self.sequence_length + self.prediction_steps].flatten())

        return np.array(X), np.array(y) if target_data is not None else None

    def prepare_data(self, df):
        sensor_columns = ['temperature', 'vibration', 'current', 'speed']
        data = df[sensor_columns].values

        scaled_data = self.scaler.fit_transform(data)

        X, y = self.create_sequences(scaled_data, scaled_data)

        return X, y, scaled_data

    def train(self, df, epochs=50, batch_size=32, validation_split=0.2):
        print("Preparing training data...")
        X, y, _ = self.prepare_data(df)

        print(f"Training data shape: X={X.shape}, y={y.shape}")

        if self.model is None:
            self.build_model()

        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        print("Training LSTM model...")
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping],
            verbose=1
        )

        self.is_trained = True
        print("LSTM training completed.")
        return history

    def predict_future(self, recent_data):
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        if isinstance(recent_data, pd.DataFrame):
            sensor_columns = ['temperature', 'vibration', 'current', 'speed']
            recent_data = recent_data[sensor_columns].values

        if len(recent_data) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} data points for prediction")

        recent_data = recent_data[-self.sequence_length:]

        scaled_data = self.scaler.transform(recent_data)
        X = scaled_data.reshape(1, self.sequence_length, self.n_features)

        prediction = self.model.predict(X, verbose=0)

        prediction_reshaped = prediction.reshape(self.prediction_steps, self.n_features)
        prediction_unscaled = self.scaler.inverse_transform(prediction_reshaped)

        return prediction_unscaled

    def predict_next_values(self, recent_data):
        predictions = self.predict_future(recent_data)

        result = {
            'temperature': predictions[:, 0],
            'vibration': predictions[:, 1],
            'current': predictions[:, 2],
            'speed': predictions[:, 3]
        }

        return result

    def detect_degradation_trend(self, recent_data, threshold_increase=0.15):
        predictions = self.predict_future(recent_data)

        if isinstance(recent_data, pd.DataFrame):
            sensor_columns = ['temperature', 'vibration', 'current', 'speed']
            recent_data = recent_data[sensor_columns].values

        current_values = recent_data[-1]
        future_values = predictions[-1]

        changes = (future_values - current_values) / (current_values + 1e-6)

        degradation_detected = {
            'temperature': changes[0] > threshold_increase,
            'vibration': changes[1] > threshold_increase,
            'current': changes[2] > threshold_increase,
            'speed': changes[3] < -threshold_increase,
            'overall': any([
                changes[0] > threshold_increase,
                changes[1] > threshold_increase,
                changes[2] > threshold_increase,
                changes[3] < -threshold_increase
            ])
        }

        return degradation_detected, changes

    def save_model(self, model_path='lstm_model.h5', scaler_path='lstm_scaler.pkl'):
        if self.model is None:
            raise ValueError("No model to save")

        self.model.save(model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"Model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")

    def load_model(self, model_path='lstm_model.h5', scaler_path='lstm_scaler.pkl'):
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError("Model or scaler file not found")

        self.model = load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        self.is_trained = True
        print("Model and scaler loaded successfully")


if __name__ == "__main__":
    from data_generation import SensorDataGenerator

    print("Generating training data...")
    generator = SensorDataGenerator()
    _, temp, vib, curr, spd, labels = generator.generate_degradation_sequence(1000)

    df = pd.DataFrame({
        'temperature': temp,
        'vibration': vib,
        'current': curr,
        'speed': spd,
        'label': labels
    })

    print("\nTraining LSTM model...")
    lstm = LSTMPredictor(sequence_length=20, prediction_steps=10)
    lstm.train(df, epochs=30)

    print("\nTesting prediction...")
    test_data = df.iloc[-50:-30]
    predictions = lstm.predict_next_values(test_data)

    print("\nPredicted future values:")
    print(f"Temperature: {predictions['temperature'][:5]}")
    print(f"Vibration: {predictions['vibration'][:5]}")

    degradation, changes = lstm.detect_degradation_trend(test_data)
    print(f"\nDegradation detected: {degradation['overall']}")
    print(f"Changes: {changes}")

    lstm.save_model()
