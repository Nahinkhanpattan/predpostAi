import numpy as np
import pandas as pd
from lstm_model import LSTMPredictor
from random_forest_model import RandomForestHealthClassifier
from rule_based_engine import RuleBasedDecisionEngine
import os


class HybridPredictiveMaintenanceModel:
    def __init__(self):
        self.lstm = LSTMPredictor(sequence_length=20, prediction_steps=10)
        self.random_forest = RandomForestHealthClassifier(n_estimators=100)
        self.rule_engine = RuleBasedDecisionEngine()
        self.is_trained = False

    def train(self, training_data_path=None, df=None, lstm_epochs=50, save_models=True):
        if df is None:
            if training_data_path is None:
                raise ValueError("Either training_data_path or df must be provided")
            df = pd.read_csv(training_data_path)

        print("="*60)
        print("HYBRID MODEL TRAINING")
        print("="*60)

        print("\n[1/2] Training LSTM for time-series prediction...")
        self.lstm.train(df, epochs=lstm_epochs, batch_size=32)

        print("\n[2/2] Training Random Forest for classification...")
        self.random_forest.train(df, test_size=0.2)

        print("\n" + "="*60)
        print("Rule-based engine initialized with default thresholds")
        print("="*60)

        self.is_trained = True

        if save_models:
            self.save_models()

        print("\n[OK] Hybrid model training complete!")
        return True

    def predict(self, current_data, historical_data=None, return_detailed=True):
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        if isinstance(current_data, dict):
            current_df = pd.DataFrame([current_data])
        elif isinstance(current_data, pd.Series):
            current_df = current_data.to_frame().T
        else:
            current_df = current_data

        current_sensor_data = {
            'temperature': float(current_df['temperature'].iloc[-1]),
            'vibration': float(current_df['vibration'].iloc[-1]),
            'current': float(current_df['current'].iloc[-1]),
            'speed': float(current_df['speed'].iloc[-1])
        }

        rf_prediction = self.random_forest.predict_single(current_sensor_data)

        lstm_trend = None
        future_predictions = None

        if historical_data is not None:
            if len(historical_data) >= self.lstm.sequence_length:
                try:
                    future_predictions = self.lstm.predict_next_values(historical_data)
                    lstm_trend, trend_changes = self.lstm.detect_degradation_trend(historical_data)
                except Exception as e:
                    print(f"Warning: LSTM prediction failed: {e}")

        final_decision = self.rule_engine.validate_prediction(
            current_sensor_data,
            rf_prediction,
            lstm_trend
        )

        failure_probability = self.rule_engine.calculate_failure_probability(
            current_sensor_data,
            rf_prediction,
            lstm_trend
        )

        result = {
            'equipment_status': final_decision['final_status'],
            'failure_probability': failure_probability,
            'decision_source': final_decision['decision_source'],
            'reason': final_decision['reason']
        }

        if return_detailed:
            result['detailed'] = {
                'current_readings': current_sensor_data,
                'random_forest': rf_prediction,
                'lstm_trend': lstm_trend,
                'future_predictions': future_predictions,
                'rule_evaluation': final_decision['rule_evaluation']
            }

        return result

    def monitor_equipment(self, data_stream):
        if isinstance(data_stream, pd.DataFrame):
            results = []

            for i in range(len(data_stream)):
                current_data = data_stream.iloc[i:i+1]

                if i >= self.lstm.sequence_length:
                    historical_data = data_stream.iloc[max(0, i-self.lstm.sequence_length):i]
                else:
                    historical_data = None

                prediction = self.predict(current_data, historical_data, return_detailed=False)
                prediction['timestamp'] = i
                results.append(prediction)

            return pd.DataFrame(results)
        else:
            raise ValueError("data_stream must be a pandas DataFrame")

    def get_model_summary(self):
        summary = {
            'is_trained': self.is_trained,
            'models': {
                'lstm': {
                    'sequence_length': self.lstm.sequence_length,
                    'prediction_steps': self.lstm.prediction_steps,
                    'trained': self.lstm.is_trained
                },
                'random_forest': {
                    'n_estimators': self.random_forest.model.n_estimators if self.random_forest.is_trained else None,
                    'trained': self.random_forest.is_trained,
                    'features': self.random_forest.feature_names if self.random_forest.is_trained else None
                },
                'rule_engine': {
                    'thresholds': self.rule_engine.rules
                }
            }
        }

        if self.random_forest.is_trained:
            summary['feature_importance'] = self.random_forest.get_feature_importance().to_dict('records')

        return summary

    def save_models(self, prefix='models/'):
        os.makedirs(prefix, exist_ok=True)

        self.lstm.save_model(
            model_path=f'{prefix}lstm_model.h5',
            scaler_path=f'{prefix}lstm_scaler.pkl'
        )

        self.random_forest.save_model(
            model_path=f'{prefix}rf_model.pkl',
            scaler_path=f'{prefix}rf_scaler.pkl',
            encoder_path=f'{prefix}rf_encoder.pkl'
        )

        print(f"\n[OK] All models saved to {prefix}")

    def load_models(self, prefix='models/'):
        self.lstm.load_model(
            model_path=f'{prefix}lstm_model.h5',
            scaler_path=f'{prefix}lstm_scaler.pkl'
        )

        self.random_forest.load_model(
            model_path=f'{prefix}rf_model.pkl',
            scaler_path=f'{prefix}rf_scaler.pkl',
            encoder_path=f'{prefix}rf_encoder.pkl'
        )

        self.is_trained = True
        print(f"\n[OK] All models loaded from {prefix}")


def display_prediction_result(result):
    status_icons = {
        'Normal': '[GREEN]',
        'Warning': '[YELLOW]',
        'Faulty': '[RED]',
        'Critical': '[RED]'
    }

    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)

    status = result['equipment_status']
    icon = status_icons.get(status, '[WHITE]')

    print(f"\nEquipment Status: {icon} {status}")
    print(f"Failure Probability: {result['failure_probability']:.1%}")
    print(f"Decision Source: {result['decision_source']}")
    print(f"Reason: {result['reason']}")

    if 'detailed' in result:
        detailed = result['detailed']

        print("\n" + "-"*60)
        print("CURRENT SENSOR READINGS")
        print("-"*60)
        for key, value in detailed['current_readings'].items():
            print(f"{key.capitalize():15s}: {value:.3f}")

        if detailed['random_forest']:
            print("\n" + "-"*60)
            print("RANDOM FOREST CLASSIFICATION")
            print("-"*60)
            rf = detailed['random_forest']
            print(f"Predicted Class: {rf['status']}")
            print(f"Confidence: {rf['confidence']:.1%}")
            print("\nClass Probabilities:")
            for cls, prob in rf['probabilities'].items():
                print(f"  {cls:10s}: {prob:.1%}")

        if detailed['lstm_trend']:
            print("\n" + "-"*60)
            print("LSTM DEGRADATION TREND ANALYSIS")
            print("-"*60)
            trend = detailed['lstm_trend']
            print(f"Overall Degradation: {'Yes [WARNING]' if trend['overall'] else 'No [OK]'}")
            print("\nParameter Trends:")
            for param in ['temperature', 'vibration', 'current', 'speed']:
                status = '[UP] Increasing' if trend[param] else '[RIGHT] Stable'
                print(f"  {param.capitalize():15s}: {status}")

    print("\n" + "="*60)


if __name__ == "__main__":
    from data_generation import SensorDataGenerator

    print("Generating training data...")
    generator = SensorDataGenerator()
    training_df = generator.generate_dataset(n_normal=2000, n_warning=800, n_faulty=500)

    print("\nInitializing and training hybrid model...")
    hybrid_model = HybridPredictiveMaintenanceModel()
    hybrid_model.train(df=training_df, lstm_epochs=30)

    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60)
    summary = hybrid_model.get_model_summary()
    print(f"Trained: {summary['is_trained']}")
    print(f"LSTM Sequence Length: {summary['models']['lstm']['sequence_length']}")
    print(f"Random Forest Estimators: {summary['models']['random_forest']['n_estimators']}")

    print("\n\nTest Case 1: Normal Operation")
    test_data = {
        'temperature': 62.0,
        'vibration': 0.024,
        'current': 5.0,
        'speed': 1800.0
    }
    _, temp, vib, curr, spd, _ = generator.generate_degradation_sequence(100)
    historical_df = pd.DataFrame({
        'temperature': temp[:50],
        'vibration': vib[:50],
        'current': curr[:50],
        'speed': spd[:50]
    })
    result = hybrid_model.predict(test_data, historical_df)
    display_prediction_result(result)

    print("\n\nTest Case 2: Critical Fault")
    test_data = {
        'temperature': 92.0,
        'vibration': 0.095,
        'current': 9.5,
        'speed': 1550.0
    }
    result = hybrid_model.predict(test_data, historical_df)
    display_prediction_result(result)
