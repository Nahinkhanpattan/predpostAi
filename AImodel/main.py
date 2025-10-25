#!/usr/bin/env python3

import pandas as pd
import numpy as np
from data_generation import SensorDataGenerator
from hybrid_model import HybridPredictiveMaintenanceModel, display_prediction_result
import os


def train_new_model():
    print("\n" + "="*70)
    print("TRAINING NEW HYBRID PREDICTIVE MAINTENANCE MODEL")
    print("="*70)

    print("\n[Step 1] Generating synthetic sensor data...")
    generator = SensorDataGenerator(seed=42)

    training_df = generator.generate_dataset(
        n_normal=2000,
        n_warning=800,
        n_faulty=500
    )

    print(f"\nGenerated {len(training_df)} training samples")
    print("\nClass distribution:")
    print(training_df['label'].value_counts())

    generator.save_to_csv(training_df, 'training_data.csv')

    _, temp, vib, curr, spd, labels = generator.generate_degradation_sequence(500)
    test_df = pd.DataFrame({
        'temperature': temp,
        'vibration': vib,
        'current': curr,
        'speed': spd,
        'label': labels
    })
    generator.save_to_csv(test_df, 'degradation_test_data.csv')

    print("\n[Step 2] Initializing hybrid model...")
    hybrid_model = HybridPredictiveMaintenanceModel()

    print("\n[Step 3] Training models (this may take a few minutes)...")
    hybrid_model.train(
        df=training_df,
        lstm_epochs=30,
        save_models=True
    )

    print("\n[Step 4] Testing on degradation sequence...")
    results = hybrid_model.monitor_equipment(test_df.iloc[:100])

    print("\nMonitoring Summary:")
    print(results['equipment_status'].value_counts())

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)

    return hybrid_model


def load_existing_model():
    print("\nLoading existing model...")

    if not os.path.exists('models/lstm_model.h5'):
        print("No existing model found. Training new model...")
        return train_new_model()

    hybrid_model = HybridPredictiveMaintenanceModel()
    hybrid_model.load_models(prefix='models/')

    print("✓ Model loaded successfully")
    return hybrid_model


def run_live_prediction(hybrid_model):
    print("\n" + "="*70)
    print("LIVE PREDICTION EXAMPLES")
    print("="*70)

    generator = SensorDataGenerator()

    print("\n\n--- Example 1: Normal Operation ---")
    test_data_normal = {
        'temperature': 62.5,
        'vibration': 0.023,
        'current': 5.1,
        'speed': 1805.0
    }

    _, temp, vib, curr, spd, _ = generator.generate_degradation_sequence(100)
    historical_df = pd.DataFrame({
        'temperature': temp[:30],
        'vibration': vib[:30],
        'current': curr[:30],
        'speed': spd[:30]
    })

    result = hybrid_model.predict(test_data_normal, historical_df, return_detailed=True)
    display_prediction_result(result)

    print("\n\n--- Example 2: Warning State ---")
    test_data_warning = {
        'temperature': 78.0,
        'vibration': 0.055,
        'current': 6.8,
        'speed': 1720.0
    }

    result = hybrid_model.predict(test_data_warning, historical_df, return_detailed=True)
    display_prediction_result(result)

    print("\n\n--- Example 3: Faulty/Critical State ---")
    test_data_critical = {
        'temperature': 92.0,
        'vibration': 0.095,
        'current': 9.2,
        'speed': 1580.0
    }

    result = hybrid_model.predict(test_data_critical, historical_df, return_detailed=True)
    display_prediction_result(result)


def run_continuous_monitoring(hybrid_model):
    print("\n" + "="*70)
    print("CONTINUOUS MONITORING SIMULATION")
    print("="*70)

    generator = SensorDataGenerator()
    print("\nGenerating degradation sequence (simulating equipment failure over time)...")

    _, temp, vib, curr, spd, labels = generator.generate_degradation_sequence(200)
    monitoring_df = pd.DataFrame({
        'temperature': temp,
        'vibration': vib,
        'current': curr,
        'speed': spd,
        'label': labels
    })

    print("Running continuous monitoring...")
    results = hybrid_model.monitor_equipment(monitoring_df)

    print("\n" + "-"*70)
    print("MONITORING RESULTS SUMMARY")
    print("-"*70)

    status_counts = results['equipment_status'].value_counts()
    print("\nStatus Distribution:")
    for status, count in status_counts.items():
        percentage = (count / len(results)) * 100
        print(f"  {status:10s}: {count:4d} readings ({percentage:5.1f}%)")

    avg_failure_prob = results['failure_probability'].mean()
    max_failure_prob = results['failure_probability'].max()

    print(f"\nAverage Failure Probability: {avg_failure_prob:.1%}")
    print(f"Maximum Failure Probability: {max_failure_prob:.1%}")

    critical_warnings = results[results['equipment_status'].isin(['Faulty', 'Critical'])]
    if len(critical_warnings) > 0:
        first_warning_time = critical_warnings.iloc[0]['timestamp']
        print(f"\nFirst critical warning at timestamp: {first_warning_time}")
        print(f"Early warning provided {len(results) - first_warning_time} steps before end")


def display_menu():
    print("\n" + "="*70)
    print("HYBRID PREDICTIVE MAINTENANCE SYSTEM")
    print("="*70)
    print("\n1. Train new model")
    print("2. Load existing model")
    print("3. Run live predictions")
    print("4. Run continuous monitoring simulation")
    print("5. Display model summary")
    print("6. Exit")
    print("\n" + "="*70)


def main():
    print("\n" + "="*70)
    print("🧠 HYBRID PREDICTIVE MAINTENANCE AI SYSTEM")
    print("="*70)
    print("\nComponents:")
    print("  • LSTM Neural Network (Time-series prediction)")
    print("  • Random Forest Classifier (Health classification)")
    print("  • Rule-Based Decision Engine (Safety logic)")
    print("="*70)

    hybrid_model = None

    while True:
        display_menu()
        choice = input("\nSelect option (1-6): ").strip()

        if choice == '1':
            hybrid_model = train_new_model()

        elif choice == '2':
            hybrid_model = load_existing_model()

        elif choice == '3':
            if hybrid_model is None:
                print("\nNo model loaded. Please train or load a model first.")
                continue
            run_live_prediction(hybrid_model)

        elif choice == '4':
            if hybrid_model is None:
                print("\nNo model loaded. Please train or load a model first.")
                continue
            run_continuous_monitoring(hybrid_model)

        elif choice == '5':
            if hybrid_model is None:
                print("\nNo model loaded. Please train or load a model first.")
                continue
            summary = hybrid_model.get_model_summary()
            print("\n" + "="*70)
            print("MODEL SUMMARY")
            print("="*70)
            print(f"\nModel Trained: {summary['is_trained']}")
            print(f"\nLSTM Configuration:")
            print(f"  - Sequence Length: {summary['models']['lstm']['sequence_length']}")
            print(f"  - Prediction Steps: {summary['models']['lstm']['prediction_steps']}")
            print(f"\nRandom Forest Configuration:")
            print(f"  - Number of Trees: {summary['models']['random_forest']['n_estimators']}")
            print(f"\nRule Engine Thresholds:")
            for key, value in summary['models']['rule_engine']['thresholds'].items():
                print(f"  - {key}: {value}")

        elif choice == '6':
            print("\nExiting... Goodbye!")
            break

        else:
            print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting...")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
