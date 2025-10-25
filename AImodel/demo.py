#!/usr/bin/env python3
"""
Example script demonstrating the Hybrid Predictive Maintenance System
"""

import pandas as pd
import numpy as np
from hybrid_model import HybridPredictiveMaintenanceModel, display_prediction_result
from data_generation import SensorDataGenerator

def demonstrate_system():
    """Demonstrate the hybrid predictive maintenance system"""
    
    print("\n" + "="*70)
    print("🧠 HYBRID PREDICTIVE MAINTENANCE SYSTEM DEMO")
    print("="*70)
    
    # Step 1: Generate training data
    print("\n[Step 1] Generating synthetic sensor data...")
    generator = SensorDataGenerator(seed=42)
    
    training_df = generator.generate_dataset(
        n_normal=1000,  # Reduced for demo
        n_warning=400,
        n_faulty=200
    )
    
    print(f"Generated {len(training_df)} training samples")
    print("Class distribution:")
    print(training_df['label'].value_counts())
    
    # Step 2: Train the hybrid model
    print("\n[Step 2] Training hybrid model...")
    hybrid_model = HybridPredictiveMaintenanceModel()
    
    # Train with fewer epochs for demo
    hybrid_model.train(
        df=training_df,
        lstm_epochs=10,  # Reduced for demo
        save_models=True
    )
    
    # Step 3: Generate test scenarios
    print("\n[Step 3] Testing different scenarios...")
    
    # Generate historical data for LSTM
    _, temp, vib, curr, spd, _ = generator.generate_degradation_sequence(50)
    historical_df = pd.DataFrame({
        'temperature': temp,
        'vibration': vib,
        'current': curr,
        'speed': spd
    })
    
    # Test Case 1: Normal Operation
    print("\n" + "-"*50)
    print("TEST CASE 1: NORMAL OPERATION")
    print("-"*50)
    
    normal_data = {
        'temperature': 62.0,
        'vibration': 0.024,
        'current': 5.0,
        'speed': 1800.0
    }
    
    result = hybrid_model.predict(normal_data, historical_df, return_detailed=True)
    display_prediction_result(result)
    
    # Test Case 2: Warning State
    print("\n" + "-"*50)
    print("TEST CASE 2: WARNING STATE")
    print("-"*50)
    
    warning_data = {
        'temperature': 78.0,
        'vibration': 0.055,
        'current': 6.8,
        'speed': 1720.0
    }
    
    result = hybrid_model.predict(warning_data, historical_df, return_detailed=True)
    display_prediction_result(result)
    
    # Test Case 3: Critical Fault
    print("\n" + "-"*50)
    print("TEST CASE 3: CRITICAL FAULT")
    print("-"*50)
    
    critical_data = {
        'temperature': 92.0,
        'vibration': 0.095,
        'current': 9.2,
        'speed': 1580.0
    }
    
    result = hybrid_model.predict(critical_data, historical_df, return_detailed=True)
    display_prediction_result(result)
    
    # Step 4: Continuous monitoring simulation
    print("\n[Step 4] Continuous monitoring simulation...")
    
    # Generate degradation sequence
    _, temp, vib, curr, spd, labels = generator.generate_degradation_sequence(100)
    monitoring_df = pd.DataFrame({
        'temperature': temp,
        'vibration': vib,
        'current': curr,
        'speed': spd,
        'label': labels
    })
    
    # Run monitoring
    results = hybrid_model.monitor_equipment(monitoring_df)
    
    # Display summary
    print("\n" + "-"*50)
    print("MONITORING RESULTS SUMMARY")
    print("-"*50)
    
    status_counts = results['equipment_status'].value_counts()
    print("\nStatus Distribution:")
    for status, count in status_counts.items():
        percentage = (count / len(results)) * 100
        print(f"  {status:10s}: {count:4d} readings ({percentage:5.1f}%)")
    
    avg_failure_prob = results['failure_probability'].mean()
    max_failure_prob = results['failure_probability'].max()
    
    print(f"\nAverage Failure Probability: {avg_failure_prob:.1%}")
    print(f"Maximum Failure Probability: {max_failure_prob:.1%}")
    
    # Find first warning
    critical_warnings = results[results['equipment_status'].isin(['Faulty', 'Critical'])]
    if len(critical_warnings) > 0:
        first_warning_time = critical_warnings.iloc[0]['timestamp']
        print(f"\nFirst critical warning at timestamp: {first_warning_time}")
        print(f"Early warning provided {len(results) - first_warning_time} steps before end")
    
    # Step 5: Model summary
    print("\n[Step 5] Model summary...")
    summary = hybrid_model.get_model_summary()
    
    print("\n" + "-"*50)
    print("MODEL SUMMARY")
    print("-"*50)
    print(f"Model Trained: {summary['is_trained']}")
    print(f"\nLSTM Configuration:")
    print(f"  - Sequence Length: {summary['models']['lstm']['sequence_length']}")
    print(f"  - Prediction Steps: {summary['models']['lstm']['prediction_steps']}")
    print(f"\nRandom Forest Configuration:")
    print(f"  - Number of Trees: {summary['models']['random_forest']['n_estimators']}")
    print(f"\nRule Engine Thresholds:")
    for key, value in summary['models']['rule_engine']['thresholds'].items():
        print(f"  - {key}: {value}")
    
    if 'feature_importance' in summary:
        print(f"\nTop 5 Most Important Features:")
        for i, feature in enumerate(summary['feature_importance'][:5]):
            print(f"  {i+1}. {feature['feature']}: {feature['importance']:.3f}")
    
    print("\n" + "="*70)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nThe hybrid predictive maintenance system is working correctly.")
    print("Key capabilities demonstrated:")
    print("✓ Data generation and preprocessing")
    print("✓ LSTM time-series prediction")
    print("✓ Random Forest classification")
    print("✓ Rule-based decision making")
    print("✓ Continuous monitoring")
    print("✓ Early warning detection")
    print("✓ Model interpretability")

def run_quick_test():
    """Run a quick test without training"""
    print("\n" + "="*70)
    print("QUICK TEST (Using Pre-trained Models)")
    print("="*70)
    
    try:
        # Try to load existing model
        hybrid_model = HybridPredictiveMaintenanceModel()
        hybrid_model.load_models(prefix='models/')
        
        print("[OK] Pre-trained model loaded successfully")
        
        # Generate test data
        generator = SensorDataGenerator()
        _, temp, vib, curr, spd, _ = generator.generate_degradation_sequence(30)
        historical_df = pd.DataFrame({
            'temperature': temp,
            'vibration': vib,
            'current': curr,
            'speed': spd
        })
        
        # Test prediction
        test_data = {
            'temperature': 75.0,
            'vibration': 0.06,
            'current': 7.0,
            'speed': 1750.0
        }
        
        result = hybrid_model.predict(test_data, historical_df, return_detailed=True)
        display_prediction_result(result)
        
        print("\n[OK] Quick test completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] Quick test failed: {e}")
        print("Please run the full demo to train a model first.")

def main():
    """Main function"""
    print("\n" + "="*70)
    print("HYBRID PREDICTIVE MAINTENANCE SYSTEM")
    print("="*70)
    print("\n1. Run full demonstration (includes training)")
    print("2. Run quick test (requires pre-trained models)")
    print("3. Exit")
    print("\n" + "="*70)
    
    choice = input("\nSelect option (1-3): ").strip()
    
    if choice == '1':
        demonstrate_system()
    elif choice == '2':
        run_quick_test()
    elif choice == '3':
        print("Exiting...")
    else:
        print("Invalid option. Please try again.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting...")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

