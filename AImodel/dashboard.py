#!/usr/bin/env python3

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
from hybrid_model import HybridPredictiveMaintenanceModel
from data_generation import SensorDataGenerator

class PredictiveMaintenanceDashboard:
    def __init__(self):
        self.hybrid_model = None
        self.data_generator = SensorDataGenerator()
        self.monitoring_data = []
        self.predictions = []
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.suptitle('Hybrid Predictive Maintenance Dashboard', fontsize=16, fontweight='bold')
        
        # Initialize subplots
        self.setup_plots()
        
    def setup_plots(self):
        """Setup the dashboard plots"""
        # Temperature plot
        self.axes[0, 0].set_title('Temperature Monitoring')
        self.axes[0, 0].set_ylabel('Temperature (°C)')
        self.axes[0, 0].grid(True, alpha=0.3)
        self.temp_line, = self.axes[0, 0].plot([], [], 'b-', linewidth=2, label='Temperature')
        self.temp_threshold = self.axes[0, 0].axhline(y=75, color='orange', linestyle='--', alpha=0.7, label='Warning')
        self.temp_critical = self.axes[0, 0].axhline(y=85, color='red', linestyle='--', alpha=0.7, label='Critical')
        self.axes[0, 0].legend()
        
        # Vibration plot
        self.axes[0, 1].set_title('Vibration Monitoring')
        self.axes[0, 1].set_ylabel('Vibration (mm/s)')
        self.axes[0, 1].grid(True, alpha=0.3)
        self.vib_line, = self.axes[0, 1].plot([], [], 'g-', linewidth=2, label='Vibration')
        self.vib_threshold = self.axes[0, 1].axhline(y=0.05, color='orange', linestyle='--', alpha=0.7, label='Warning')
        self.vib_critical = self.axes[0, 1].axhline(y=0.08, color='red', linestyle='--', alpha=0.7, label='Critical')
        self.axes[0, 1].legend()
        
        # Current plot
        self.axes[1, 0].set_title('Current Monitoring')
        self.axes[1, 0].set_ylabel('Current (A)')
        self.axes[1, 0].set_xlabel('Time')
        self.axes[1, 0].grid(True, alpha=0.3)
        self.curr_line, = self.axes[1, 0].plot([], [], 'purple', linewidth=2, label='Current')
        self.curr_threshold = self.axes[1, 0].axhline(y=6.5, color='orange', linestyle='--', alpha=0.7, label='Warning')
        self.curr_critical = self.axes[1, 0].axhline(y=8.0, color='red', linestyle='--', alpha=0.7, label='Critical')
        self.axes[1, 0].legend()
        
        # Status and prediction plot
        self.axes[1, 1].set_title('Equipment Status & Predictions')
        self.axes[1, 1].set_ylabel('Failure Probability (%)')
        self.axes[1, 1].set_xlabel('Time')
        self.axes[1, 1].grid(True, alpha=0.3)
        self.prob_line, = self.axes[1, 1].plot([], [], 'r-', linewidth=2, label='Failure Probability')
        self.axes[1, 1].set_ylim(0, 100)
        self.axes[1, 1].legend()
        
        # Add status text
        self.status_text = self.axes[1, 1].text(0.02, 0.95, '', transform=self.axes[1, 1].transAxes, 
                                              fontsize=12, verticalalignment='top',
                                              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
    def load_model(self):
        """Load the trained hybrid model"""
        try:
            self.hybrid_model = HybridPredictiveMaintenanceModel()
            self.hybrid_model.load_models(prefix='models/')
            print("[OK] Model loaded successfully")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            return False
    
    def generate_live_data(self):
        """Generate live sensor data"""
        # Generate a single data point
        temp = np.random.normal(65, 5)
        vib = np.random.normal(0.03, 0.01)
        curr = np.random.normal(5.5, 0.5)
        speed = np.random.normal(1800, 50)
        
        # Add some degradation trend over time
        if len(self.monitoring_data) > 50:
            degradation_factor = (len(self.monitoring_data) - 50) / 100
            temp += degradation_factor * 20
            vib += degradation_factor * 0.05
            curr += degradation_factor * 2
            speed -= degradation_factor * 200
        
        return {
            'timestamp': datetime.now(),
            'temperature': max(0, temp),
            'vibration': max(0, vib),
            'current': max(0, curr),
            'speed': max(0, speed)
        }
    
    def update_dashboard(self, frame):
        """Update the dashboard with new data"""
        if self.hybrid_model is None:
            return
        
        # Generate new data point
        new_data = self.generate_live_data()
        self.monitoring_data.append(new_data)
        
        # Keep only last 100 points for visualization
        if len(self.monitoring_data) > 100:
            self.monitoring_data = self.monitoring_data[-100:]
        
        # Make prediction
        current_sensor_data = {
            'temperature': new_data['temperature'],
            'vibration': new_data['vibration'],
            'current': new_data['current'],
            'speed': new_data['speed']
        }
        
        # Prepare historical data for LSTM
        if len(self.monitoring_data) >= 20:
            historical_df = pd.DataFrame(self.monitoring_data[-20:])
            historical_df = historical_df[['temperature', 'vibration', 'current', 'speed']]
        else:
            historical_df = None
        
        try:
            prediction = self.hybrid_model.predict(current_sensor_data, historical_df, return_detailed=False)
            self.predictions.append(prediction)
            
            # Keep only last 100 predictions
            if len(self.predictions) > 100:
                self.predictions = self.predictions[-100:]
        except Exception as e:
            print(f"Prediction error: {e}")
            return
        
        # Update plots
        self.update_plots()
        
    def update_plots(self):
        """Update all plot data"""
        if len(self.monitoring_data) < 2:
            return
        
        # Extract data
        timestamps = [d['timestamp'] for d in self.monitoring_data]
        temperatures = [d['temperature'] for d in self.monitoring_data]
        vibrations = [d['vibration'] for d in self.monitoring_data]
        currents = [d['current'] for d in self.monitoring_data]
        failure_probs = [p['failure_probability'] * 100 for p in self.predictions]
        
        # Update temperature plot
        self.temp_line.set_data(range(len(temperatures)), temperatures)
        self.axes[0, 0].relim()
        self.axes[0, 0].autoscale_view()
        
        # Update vibration plot
        self.vib_line.set_data(range(len(vibrations)), vibrations)
        self.axes[0, 1].relim()
        self.axes[0, 1].autoscale_view()
        
        # Update current plot
        self.curr_line.set_data(range(len(currents)), currents)
        self.axes[1, 0].relim()
        self.axes[1, 0].autoscale_view()
        
        # Update probability plot
        if failure_probs:
            self.prob_line.set_data(range(len(failure_probs)), failure_probs)
            self.axes[1, 1].relim()
            self.axes[1, 1].autoscale_view()
        
        # Update status text
        if self.predictions:
            latest_pred = self.predictions[-1]
            status = latest_pred['equipment_status']
            prob = latest_pred['failure_probability'] * 100
            source = latest_pred['decision_source']
            
            status_colors = {
                'Normal': 'green',
                'Warning': 'orange', 
                'Faulty': 'red',
                'Critical': 'darkred'
            }
            
            color = status_colors.get(status, 'black')
            status_text = f"Status: {status}\nFailure Prob: {prob:.1f}%\nSource: {source}"
            self.status_text.set_text(status_text)
            self.status_text.set_color(color)
    
    def run_dashboard(self, duration_minutes=5):
        """Run the live dashboard"""
        if not self.load_model():
            print("[ERROR] Cannot start dashboard without trained model")
            return
        
        print(f"[INFO] Starting live dashboard for {duration_minutes} minutes...")
        print("[INFO] Close the plot window to stop the dashboard")
        
        # Create animation
        ani = animation.FuncAnimation(self.fig, self.update_dashboard, interval=1000, blit=False)
        
        # Show the dashboard
        plt.show()
        
        print("[INFO] Dashboard stopped")

def run_static_analysis():
    """Run a static analysis and show results"""
    print("\n" + "="*70)
    print("STATIC ANALYSIS DASHBOARD")
    print("="*70)
    
    # Load model
    hybrid_model = HybridPredictiveMaintenanceModel()
    try:
        hybrid_model.load_models(prefix='models/')
        print("[OK] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return
    
    # Generate test data
    generator = SensorDataGenerator()
    _, temp, vib, curr, spd, labels = generator.generate_degradation_sequence(200)
    
    # Create monitoring data
    monitoring_data = []
    predictions = []
    
    for i in range(len(temp)):
        data_point = {
            'timestamp': i,
            'temperature': temp[i],
            'vibration': vib[i],
            'current': curr[i],
            'speed': spd[i],
            'label': labels[i]
        }
        monitoring_data.append(data_point)
        
        # Make prediction
        current_sensor_data = {
            'temperature': temp[i],
            'vibration': vib[i],
            'current': curr[i],
            'speed': spd[i]
        }
        
        # Prepare historical data
        if i >= 20:
            historical_df = pd.DataFrame(monitoring_data[i-20:i])
            historical_df = historical_df[['temperature', 'vibration', 'current', 'speed']]
        else:
            historical_df = None
        
        try:
            prediction = hybrid_model.predict(current_sensor_data, historical_df, return_detailed=False)
            predictions.append(prediction)
        except Exception as e:
            print(f"Prediction error at step {i}: {e}")
            predictions.append({'equipment_status': 'Normal', 'failure_probability': 0.0})
    
    # Create static plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Static Analysis: Equipment Degradation Over Time', fontsize=16, fontweight='bold')
    
    # Temperature plot
    axes[0, 0].plot(range(len(temp)), temp, 'b-', linewidth=2, label='Temperature')
    axes[0, 0].axhline(y=75, color='orange', linestyle='--', alpha=0.7, label='Warning')
    axes[0, 0].axhline(y=85, color='red', linestyle='--', alpha=0.7, label='Critical')
    axes[0, 0].set_title('Temperature Monitoring')
    axes[0, 0].set_ylabel('Temperature (°C)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Vibration plot
    axes[0, 1].plot(range(len(vib)), vib, 'g-', linewidth=2, label='Vibration')
    axes[0, 1].axhline(y=0.05, color='orange', linestyle='--', alpha=0.7, label='Warning')
    axes[0, 1].axhline(y=0.08, color='red', linestyle='--', alpha=0.7, label='Critical')
    axes[0, 1].set_title('Vibration Monitoring')
    axes[0, 1].set_ylabel('Vibration (mm/s)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Current plot
    axes[1, 0].plot(range(len(curr)), curr, 'purple', linewidth=2, label='Current')
    axes[1, 0].axhline(y=6.5, color='orange', linestyle='--', alpha=0.7, label='Warning')
    axes[1, 0].axhline(y=8.0, color='red', linestyle='--', alpha=0.7, label='Critical')
    axes[1, 0].set_title('Current Monitoring')
    axes[1, 0].set_ylabel('Current (A)')
    axes[1, 0].set_xlabel('Time Steps')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Failure probability plot
    failure_probs = [p['failure_probability'] * 100 for p in predictions]
    axes[1, 1].plot(range(len(failure_probs)), failure_probs, 'r-', linewidth=2, label='Failure Probability')
    axes[1, 1].set_title('Predicted Failure Probability')
    axes[1, 1].set_ylabel('Failure Probability (%)')
    axes[1, 1].set_xlabel('Time Steps')
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*70)
    print("ANALYSIS SUMMARY")
    print("="*70)
    
    status_counts = {}
    for pred in predictions:
        status = pred['equipment_status']
        status_counts[status] = status_counts.get(status, 0) + 1
    
    print("\nStatus Distribution:")
    for status, count in status_counts.items():
        percentage = (count / len(predictions)) * 100
        print(f"  {status:10s}: {count:4d} readings ({percentage:5.1f}%)")
    
    avg_failure_prob = np.mean(failure_probs)
    max_failure_prob = np.max(failure_probs)
    
    print(f"\nAverage Failure Probability: {avg_failure_prob:.1f}%")
    print(f"Maximum Failure Probability: {max_failure_prob:.1f}%")
    
    # Find first warning
    first_warning = None
    for i, pred in enumerate(predictions):
        if pred['equipment_status'] in ['Warning', 'Faulty', 'Critical']:
            first_warning = i
            break
    
    if first_warning is not None:
        print(f"\nFirst warning detected at step: {first_warning}")
        print(f"Early warning provided {len(predictions) - first_warning} steps before end")

def main():
    """Main function to run the dashboard"""
    print("\n" + "="*70)
    print("PREDICTIVE MAINTENANCE DASHBOARD")
    print("="*70)
    print("\n1. Run live dashboard (real-time monitoring)")
    print("2. Run static analysis (historical data)")
    print("3. Exit")
    print("\n" + "="*70)
    
    choice = input("\nSelect option (1-3): ").strip()
    
    if choice == '1':
        dashboard = PredictiveMaintenanceDashboard()
        duration = input("Enter monitoring duration in minutes (default 5): ").strip()
        try:
            duration = int(duration) if duration else 5
        except ValueError:
            duration = 5
        dashboard.run_dashboard(duration)
    
    elif choice == '2':
        run_static_analysis()
    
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

