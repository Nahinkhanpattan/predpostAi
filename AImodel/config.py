# Configuration file for Hybrid Predictive Maintenance System

# Model Configuration
MODEL_CONFIG = {
    'lstm': {
        'sequence_length': 20,
        'prediction_steps': 10,
        'epochs': 30,
        'batch_size': 32,
        'validation_split': 0.2,
        'early_stopping_patience': 10
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 15,
        'random_state': 42,
        'test_size': 0.2
    },
    'rule_engine': {
        'degradation_threshold': 0.15
    }
}

# Sensor Thresholds
THRESHOLDS = {
    'critical': {
        'temperature': 85.0,      # °C
        'vibration': 0.08,        # mm/s
        'current': 8.0,           # A
        'speed_low': 1600.0       # RPM
    },
    'warning': {
        'temperature': 75.0,      # °C
        'vibration': 0.05,        # mm/s
        'current': 6.5,           # A
        'speed_low': 1700.0       # RPM
    }
}

# Data Generation Parameters
DATA_CONFIG = {
    'normal': {
        'temperature': {'mean': 60.0, 'std': 3.0},
        'vibration': {'mean': 0.02, 'std': 0.005},
        'current': {'mean': 5.0, 'std': 0.5},
        'speed': {'mean': 1800.0, 'std': 50.0}
    },
    'warning': {
        'temperature': {'mean': 75.0, 'std': 5.0},
        'vibration': {'mean': 0.05, 'std': 0.01},
        'current': {'mean': 6.5, 'std': 0.8},
        'speed': {'mean': 1850.0, 'std': 100.0}
    },
    'faulty': {
        'temperature': {'mean': 90.0, 'std': 8.0},
        'vibration': {'mean': 0.09, 'std': 0.02},
        'current': {'mean': 8.5, 'std': 1.2},
        'speed': {'mean': 1650.0, 'std': 150.0}
    }
}

# Training Data Configuration
TRAINING_CONFIG = {
    'n_normal': 2000,
    'n_warning': 800,
    'n_faulty': 500,
    'random_seed': 42
}

# Dashboard Configuration
DASHBOARD_CONFIG = {
    'update_interval': 1000,      # milliseconds
    'max_data_points': 100,
    'figure_size': (15, 10),
    'colors': {
        'normal': 'green',
        'warning': 'orange',
        'faulty': 'red',
        'critical': 'darkred'
    }
}

# File Paths
PATHS = {
    'models_dir': 'models/',
    'data_dir': 'data/',
    'logs_dir': 'logs/',
    'lstm_model': 'models/lstm_model.h5',
    'lstm_scaler': 'models/lstm_scaler.pkl',
    'rf_model': 'models/rf_model.pkl',
    'rf_scaler': 'models/rf_scaler.pkl',
    'rf_encoder': 'models/rf_encoder.pkl'
}

# Alert Configuration
ALERT_CONFIG = {
    'levels': {
        'normal': {'color': 'green', 'priority': 0},
        'warning': {'color': 'orange', 'priority': 1},
        'faulty': {'color': 'red', 'priority': 2},
        'critical': {'color': 'darkred', 'priority': 3}
    },
    'notification': {
        'email_enabled': False,
        'sms_enabled': False,
        'webhook_enabled': False
    }
}

# Performance Monitoring
PERFORMANCE_CONFIG = {
    'metrics': {
        'accuracy_threshold': 0.95,
        'precision_threshold': 0.90,
        'recall_threshold': 0.90,
        'f1_threshold': 0.90
    },
    'monitoring': {
        'enable_performance_logging': True,
        'log_interval': 100,  # predictions
        'save_predictions': True
    }
}

