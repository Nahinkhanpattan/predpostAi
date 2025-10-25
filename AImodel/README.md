# 🧠 Hybrid Predictive Maintenance AI System

A comprehensive hybrid AI model that combines **LSTM Neural Networks**, **Random Forest Classifiers**, and **Rule-Based Decision Engines** for predictive maintenance of industrial equipment.

## 🎯 Overview

This system implements a three-layer hybrid architecture that mimics how human maintenance engineers think:

1. **LSTM (Deep Learning)** → Learns patterns and predicts future sensor values
2. **Random Forest (Machine Learning)** → Classifies current equipment health state  
3. **Rule-Based System** → Applies safety thresholds and human-understandable logic

## 🏗️ Architecture

```
┌──────────────────────────┐
│ Simulated / Real Sensors │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│   Data Preprocessing     │
└────────────┬─────────────┘
             │
   ┌─────────┴─────────┐
   ▼                   ▼
┌──────────────────────┐   ┌──────────────────────┐
│  LSTM Model          │   │  Random Forest Model │
│ (Predict future data)│   │ (Classify health)    │
└─────────┬────────────┘   └─────────┬────────────┘
          ▼                          ▼
        ┌────────────────────────────────┐
        │   Rule-Based Decision System   │
        │ (Applies logic & thresholds)   │
        └──────────────┬────────────────┘
                       ▼
        ┌──────────────────────────┐
        │ Dashboard & Alerts (UI) │
        └──────────────────────────┘
```

## 📁 Project Structure

```
predpostai/
├── main.py                    # Main application entry point
├── hybrid_model.py           # Core hybrid model implementation
├── lstm_model.py             # LSTM neural network for time-series prediction
├── random_forest_model.py    # Random Forest classifier for health classification
├── rule_based_engine.py      # Rule-based decision engine
├── data_generation.py        # Synthetic sensor data generator
├── dashboard.py              # Visualization dashboard
├── requirements.txt          # Python dependencies
└── models/                   # Trained model files (created after training)
    ├── lstm_model.h5
    ├── lstm_scaler.pkl
    ├── rf_model.pkl
    ├── rf_scaler.pkl
    └── rf_encoder.pkl
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the System

```bash
python main.py
```

### 3. Select Training Option

Choose option 1 to train a new model or option 2 to load existing models.

## 🔧 Components

### 1. LSTM Model (`lstm_model.py`)

**Purpose**: Predicts future sensor values and detects degradation trends

**Key Features**:
- Sequence length: 20 time steps
- Prediction horizon: 10 future steps
- Detects degradation trends with 15% threshold
- Handles temperature, vibration, current, and speed sensors

**Architecture**:
```python
LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(32) → Dense(40)
```

### 2. Random Forest Model (`random_forest_model.py`)

**Purpose**: Classifies equipment health state based on current and derived features

**Key Features**:
- 100 decision trees
- Balanced class weights
- Feature engineering (ratios, rolling statistics)
- 99.55% accuracy on test data

**Features Used**:
- Raw sensor values (temperature, vibration, current, speed)
- Derived features (ratios, power estimates)
- Rolling statistics (mean, std, max)

### 3. Rule-Based Engine (`rule_based_engine.py`)

**Purpose**: Applies safety thresholds and domain knowledge

**Key Features**:
- Critical and warning thresholds for each sensor
- Combined condition detection
- Override logic for safety
- Failure probability calculation

**Thresholds**:
```python
Critical Thresholds:
- Temperature: 85°C
- Vibration: 0.08 mm/s
- Current: 8.0 A
- Speed: 1600 RPM

Warning Thresholds:
- Temperature: 75°C
- Vibration: 0.05 mm/s
- Current: 6.5 A
- Speed: 1700 RPM
```

### 4. Data Generator (`data_generation.py`)

**Purpose**: Generates realistic synthetic sensor data for training and testing

**Key Features**:
- Normal, warning, and faulty operation modes
- Degradation sequences simulating equipment failure
- Configurable parameters and noise levels
- CSV export functionality

## 📊 Usage Examples

### Training a New Model

```python
from hybrid_model import HybridPredictiveMaintenanceModel
from data_generation import SensorDataGenerator

# Generate training data
generator = SensorDataGenerator()
training_df = generator.generate_dataset(n_normal=2000, n_warning=800, n_faulty=500)

# Train hybrid model
hybrid_model = HybridPredictiveMaintenanceModel()
hybrid_model.train(df=training_df, lstm_epochs=30, save_models=True)
```

### Making Predictions

```python
# Single prediction
current_data = {
    'temperature': 78.0,
    'vibration': 0.055,
    'current': 6.8,
    'speed': 1720.0
}

result = hybrid_model.predict(current_data, historical_data, return_detailed=True)
print(f"Status: {result['equipment_status']}")
print(f"Failure Probability: {result['failure_probability']:.1%}")
```

### Continuous Monitoring

```python
# Monitor equipment over time
results = hybrid_model.monitor_equipment(data_stream)
print(results['equipment_status'].value_counts())
```

## 📈 Performance Metrics

### LSTM Model
- **Training Loss**: ~0.76 (MAE)
- **Validation Loss**: ~1.12 (MAE)
- **Degradation Detection**: 15% threshold sensitivity

### Random Forest Model
- **Training Accuracy**: 100.0%
- **Testing Accuracy**: 99.55%
- **Precision/Recall**: 99%+ across all classes

### Hybrid System
- **Early Warning**: Detects issues 50+ steps before failure
- **False Positive Rate**: <5%
- **Decision Confidence**: 85%+ for critical decisions

## 🎛️ Dashboard Features

The visualization dashboard (`dashboard.py`) provides:

1. **Live Monitoring**: Real-time sensor data visualization
2. **Static Analysis**: Historical data analysis
3. **Threshold Visualization**: Warning and critical limits
4. **Status Tracking**: Equipment health over time
5. **Failure Probability**: Risk assessment trends

### Running the Dashboard

```bash
python dashboard.py
```

Choose between:
- Live dashboard (real-time monitoring)
- Static analysis (historical data review)

## 🔧 Configuration

### Model Parameters

```python
# LSTM Configuration
sequence_length = 20
prediction_steps = 10
epochs = 30

# Random Forest Configuration
n_estimators = 100
max_depth = 15

# Rule Engine Thresholds
critical_temperature = 85.0
critical_vibration = 0.08
critical_current = 8.0
critical_speed_low = 1600.0
```

### Data Generation Parameters

```python
# Normal Operation
base_temperature = 60.0
base_vibration = 0.02
base_current = 5.0
base_speed = 1800.0

# Degradation Simulation
degradation_threshold = 0.15
```

## 🧪 Testing

### Individual Component Tests

```bash
# Test data generation
python data_generation.py

# Test LSTM model
python lstm_model.py

# Test Random Forest model
python random_forest_model.py

# Test rule-based engine
python rule_based_engine.py

# Test hybrid model
python hybrid_model.py
```

### Example Test Results

```
Test Case 1: Normal Operation
Status: Normal
Failure Probability: 5.0%
Decision Source: ml_prediction

Test Case 2: Warning State
Status: Warning
Failure Probability: 20.0%
Decision Source: lstm_trend_detection

Test Case 3: Critical Fault
Status: Critical
Failure Probability: 100.0%
Decision Source: rule_override
```

## 🔍 Model Interpretability

### Feature Importance (Random Forest)

1. **Vibration**: 32.6% - Most important indicator
2. **Temperature**: 25.4% - Second most important
3. **Temperature/Vibration Ratio**: 14.2% - Combined effect
4. **Current/Speed Ratio**: 12.6% - Power efficiency
5. **Current**: 8.6% - Direct load indicator

### Decision Sources

- **ML Prediction**: Random Forest classification (85%+ confidence)
- **LSTM Trend Detection**: Degradation pattern recognition
- **Rule Override**: Safety threshold violations
- **Rule-Based**: Multiple warning conditions

## 🚨 Alert System

The system provides three levels of alerts:

1. **Normal** 🟢: All parameters within safe ranges
2. **Warning** 🟡: One or more parameters approaching limits
3. **Faulty** 🔴: Multiple parameters exceeding warning thresholds
4. **Critical** 🔴: Safety-critical thresholds exceeded

## 🔄 Workflow Example

1. **Data Collection**: Sensors continuously monitor equipment
2. **LSTM Analysis**: Predicts future sensor values and trends
3. **Random Forest Classification**: Determines current health state
4. **Rule Engine Validation**: Applies safety logic and thresholds
5. **Decision Fusion**: Combines all inputs for final decision
6. **Alert Generation**: Triggers appropriate maintenance actions

## 🛠️ Customization

### Adding New Sensors

1. Update `data_generation.py` to include new sensor
2. Modify feature creation in `random_forest_model.py`
3. Update LSTM input dimensions
4. Add thresholds to `rule_based_engine.py`

### Adjusting Thresholds

```python
# Update rule engine thresholds
engine = RuleBasedDecisionEngine()
engine.update_thresholds({
    'critical_temperature': 90.0,  # New critical threshold
    'warning_temperature': 80.0   # New warning threshold
})
```

### Model Retraining

```python
# Retrain with new data
hybrid_model.train(df=new_training_data, lstm_epochs=50)
```

## 📚 Dependencies

- **numpy**: Numerical computations
- **pandas**: Data manipulation
- **scikit-learn**: Machine learning algorithms
- **tensorflow**: Deep learning framework
- **matplotlib**: Visualization
- **joblib**: Model serialization

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- TensorFlow team for the deep learning framework
- Scikit-learn contributors for machine learning tools
- Industrial maintenance experts for domain knowledge

## 📞 Support

For questions or issues:
1. Check the documentation above
2. Review the example code
3. Test individual components
4. Create an issue with detailed description

---

**Built with ❤️ for Industrial AI and Predictive Maintenance**

