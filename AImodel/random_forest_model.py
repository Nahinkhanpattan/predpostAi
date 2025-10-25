import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os


class RandomForestHealthClassifier:
    def __init__(self, n_estimators=100, max_depth=15, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight='balanced'
        )
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_names = None
        self.class_names = None

    def create_features(self, df, include_derived=True):
        features = df[['temperature', 'vibration', 'current', 'speed']].copy()

        if include_derived:
            features['temp_vibration_ratio'] = features['temperature'] / (features['vibration'] + 1e-6)
            features['current_speed_ratio'] = features['current'] / (features['speed'] + 1e-6)
            features['power_estimate'] = features['current'] * features['speed'] / 1000

            if len(df) > 5:
                features['temp_rolling_mean'] = features['temperature'].rolling(window=5, min_periods=1).mean()
                features['vibration_rolling_std'] = features['vibration'].rolling(window=5, min_periods=1).std().fillna(0)
                features['current_rolling_max'] = features['current'].rolling(window=5, min_periods=1).max()
            else:
                features['temp_rolling_mean'] = features['temperature']
                features['vibration_rolling_std'] = 0
                features['current_rolling_max'] = features['current']

        return features

    def prepare_data(self, df):
        X = self.create_features(df)
        self.feature_names = X.columns.tolist()

        if 'label' in df.columns:
            y = self.label_encoder.fit_transform(df['label'])
            self.class_names = self.label_encoder.classes_.tolist()
            return X, y
        else:
            return X, None

    def train(self, df, test_size=0.2):
        print("Preparing training data...")
        X, y = self.prepare_data(df)

        X_scaled = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y
        )

        print(f"Training Random Forest with {len(X_train)} samples...")
        self.model.fit(X_train, y_train)

        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)

        print(f"Training accuracy: {train_score:.4f}")
        print(f"Testing accuracy: {test_score:.4f}")

        y_pred = self.model.predict(X_test)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=self.class_names))

        self.is_trained = True
        return test_score

    def predict(self, df):
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        X = self.create_features(df)
        X_scaled = self.scaler.transform(X)

        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)

        predicted_labels = self.label_encoder.inverse_transform(predictions)

        return predicted_labels, probabilities

    def predict_single(self, sensor_data):
        if isinstance(sensor_data, dict):
            df = pd.DataFrame([sensor_data])
        elif isinstance(sensor_data, pd.Series):
            df = sensor_data.to_frame().T
        else:
            df = pd.DataFrame([sensor_data], columns=['temperature', 'vibration', 'current', 'speed'])

        predicted_labels, probabilities = self.predict(df)

        result = {
            'status': predicted_labels[0],
            'confidence': float(np.max(probabilities[0])),
            'probabilities': {
                self.class_names[i]: float(probabilities[0][i])
                for i in range(len(self.class_names))
            }
        }

        return result

    def get_feature_importance(self):
        if not self.is_trained:
            raise ValueError("Model must be trained first")

        importances = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

        return feature_importance

    def save_model(self, model_path='rf_model.pkl', scaler_path='rf_scaler.pkl', encoder_path='rf_encoder.pkl'):
        if not self.is_trained:
            raise ValueError("No trained model to save")

        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        joblib.dump(self.label_encoder, encoder_path)

        metadata = {
            'feature_names': self.feature_names,
            'class_names': self.class_names
        }
        joblib.dump(metadata, 'rf_metadata.pkl')

        print(f"Model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
        print(f"Encoder saved to {encoder_path}")

    def load_model(self, model_path='rf_model.pkl', scaler_path='rf_scaler.pkl', encoder_path='rf_encoder.pkl'):
        if not all(os.path.exists(p) for p in [model_path, scaler_path, encoder_path]):
            raise FileNotFoundError("One or more model files not found")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(encoder_path)

        metadata = joblib.load('rf_metadata.pkl')
        self.feature_names = metadata['feature_names']
        self.class_names = metadata['class_names']

        self.is_trained = True
        print("Random Forest model loaded successfully")


if __name__ == "__main__":
    from data_generation import SensorDataGenerator

    print("Generating training data...")
    generator = SensorDataGenerator()
    df = generator.generate_dataset(n_normal=2000, n_warning=800, n_faulty=500)

    print("\nTraining Random Forest classifier...")
    rf = RandomForestHealthClassifier(n_estimators=100)
    rf.train(df)

    print("\nFeature Importance:")
    print(rf.get_feature_importance())

    print("\nTesting single prediction...")
    test_sample = {
        'temperature': 85.0,
        'vibration': 0.08,
        'current': 7.5,
        'speed': 1700.0
    }
    result = rf.predict_single(test_sample)
    print(f"\nPrediction: {result['status']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print("Probabilities:", result['probabilities'])

    rf.save_model()
