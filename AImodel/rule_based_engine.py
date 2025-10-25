import numpy as np


class RuleBasedDecisionEngine:
    def __init__(self):
        self.rules = {
            'critical_temperature': 85.0,
            'critical_vibration': 0.08,
            'critical_current': 8.0,
            'critical_speed_low': 1600.0,
            'warning_temperature': 75.0,
            'warning_vibration': 0.05,
            'warning_current': 6.5,
            'warning_speed_low': 1700.0,
            'degradation_threshold': 0.15
        }

        self.status_priority = {
            'Normal': 0,
            'Warning': 1,
            'Faulty': 2,
            'Critical': 3
        }

    def check_critical_thresholds(self, sensor_data):
        violations = []

        if sensor_data.get('temperature', 0) > self.rules['critical_temperature']:
            violations.append('temperature_critical')

        if sensor_data.get('vibration', 0) > self.rules['critical_vibration']:
            violations.append('vibration_critical')

        if sensor_data.get('current', 0) > self.rules['critical_current']:
            violations.append('current_critical')

        if sensor_data.get('speed', float('inf')) < self.rules['critical_speed_low']:
            violations.append('speed_critical')

        return violations

    def check_warning_thresholds(self, sensor_data):
        violations = []

        if sensor_data.get('temperature', 0) > self.rules['warning_temperature']:
            violations.append('temperature_warning')

        if sensor_data.get('vibration', 0) > self.rules['warning_vibration']:
            violations.append('vibration_warning')

        if sensor_data.get('current', 0) > self.rules['warning_current']:
            violations.append('current_warning')

        if sensor_data.get('speed', float('inf')) < self.rules['warning_speed_low']:
            violations.append('speed_warning')

        return violations

    def check_combined_conditions(self, sensor_data):
        temp = sensor_data.get('temperature', 0)
        vib = sensor_data.get('vibration', 0)
        curr = sensor_data.get('current', 0)

        if temp > self.rules['warning_temperature'] and vib > self.rules['warning_vibration']:
            return 'temp_vibration_combined_risk'

        if curr > self.rules['warning_current'] and vib > self.rules['critical_vibration']:
            return 'current_vibration_critical'

        return None

    def evaluate_rules(self, sensor_data):
        critical_violations = self.check_critical_thresholds(sensor_data)
        warning_violations = self.check_warning_thresholds(sensor_data)
        combined_condition = self.check_combined_conditions(sensor_data)

        if critical_violations:
            status = 'Critical'
            reason = f"Critical thresholds exceeded: {', '.join(critical_violations)}"
        elif combined_condition == 'current_vibration_critical':
            status = 'Critical'
            reason = "Combined critical condition: high current and vibration"
        elif len(warning_violations) >= 3:
            status = 'Faulty'
            reason = f"Multiple warning thresholds exceeded: {', '.join(warning_violations)}"
        elif combined_condition == 'temp_vibration_combined_risk':
            status = 'Warning'
            reason = "Combined warning: elevated temperature and vibration"
        elif warning_violations:
            status = 'Warning'
            reason = f"Warning thresholds exceeded: {', '.join(warning_violations)}"
        else:
            status = 'Normal'
            reason = "All parameters within normal range"

        return {
            'status': status,
            'reason': reason,
            'critical_violations': critical_violations,
            'warning_violations': warning_violations
        }

    def apply_override_logic(self, ml_prediction, rule_evaluation):
        ml_status = ml_prediction.get('status', 'Normal')
        rule_status = rule_evaluation['status']

        ml_priority = self.status_priority.get(ml_status, 0)
        rule_priority = self.status_priority.get(rule_status, 0)

        if rule_status == 'Critical':
            return {
                'final_status': 'Critical',
                'decision_source': 'rule_override',
                'reason': 'Critical safety threshold exceeded',
                'details': rule_evaluation['reason']
            }

        if rule_priority > ml_priority:
            return {
                'final_status': rule_status,
                'decision_source': 'rule_based',
                'reason': 'Rule-based system detected higher severity',
                'details': rule_evaluation['reason']
            }

        return {
            'final_status': ml_status,
            'decision_source': 'ml_prediction',
            'reason': 'ML prediction used',
            'ml_confidence': ml_prediction.get('confidence', 0.0)
        }

    def validate_prediction(self, sensor_data, ml_prediction, lstm_trend=None):
        rule_evaluation = self.evaluate_rules(sensor_data)

        decision = self.apply_override_logic(ml_prediction, rule_evaluation)

        if lstm_trend and lstm_trend.get('overall', False):
            if decision['final_status'] == 'Normal':
                decision['final_status'] = 'Warning'
                decision['reason'] = 'LSTM detected degradation trend'
                decision['decision_source'] = 'lstm_trend_detection'

        result = {
            'final_status': decision['final_status'],
            'decision_source': decision['decision_source'],
            'reason': decision['reason'],
            'rule_evaluation': rule_evaluation,
            'ml_prediction': ml_prediction
        }

        if lstm_trend:
            result['lstm_trend'] = lstm_trend

        return result

    def calculate_failure_probability(self, sensor_data, ml_prediction, lstm_trend=None):
        base_probability = 0.0

        critical_violations = self.check_critical_thresholds(sensor_data)
        warning_violations = self.check_warning_thresholds(sensor_data)

        base_probability += len(critical_violations) * 0.25
        base_probability += len(warning_violations) * 0.10

        ml_status = ml_prediction.get('status', 'Normal')
        if ml_status == 'Faulty':
            base_probability += 0.30
        elif ml_status == 'Warning':
            base_probability += 0.15

        if lstm_trend and lstm_trend.get('overall', False):
            base_probability += 0.20

        failure_probability = min(base_probability, 1.0)

        return failure_probability

    def update_thresholds(self, new_thresholds):
        self.rules.update(new_thresholds)
        print(f"Updated thresholds: {new_thresholds}")


if __name__ == "__main__":
    engine = RuleBasedDecisionEngine()

    print("Test Case 1: Normal Operation")
    sensor_data = {
        'temperature': 62.0,
        'vibration': 0.024,
        'current': 5.0,
        'speed': 1800.0
    }
    result = engine.evaluate_rules(sensor_data)
    print(f"Status: {result['status']}")
    print(f"Reason: {result['reason']}\n")

    print("Test Case 2: Warning Condition")
    sensor_data = {
        'temperature': 78.0,
        'vibration': 0.055,
        'current': 6.8,
        'speed': 1750.0
    }
    result = engine.evaluate_rules(sensor_data)
    print(f"Status: {result['status']}")
    print(f"Reason: {result['reason']}\n")

    print("Test Case 3: Critical Condition")
    sensor_data = {
        'temperature': 92.0,
        'vibration': 0.095,
        'current': 9.5,
        'speed': 1550.0
    }
    result = engine.evaluate_rules(sensor_data)
    print(f"Status: {result['status']}")
    print(f"Reason: {result['reason']}\n")

    print("Test Case 4: Hybrid Decision")
    ml_prediction = {'status': 'Normal', 'confidence': 0.85}
    rule_result = engine.evaluate_rules(sensor_data)
    decision = engine.validate_prediction(sensor_data, ml_prediction)
    print(f"Final Status: {decision['final_status']}")
    print(f"Decision Source: {decision['decision_source']}")
    print(f"Reason: {decision['reason']}\n")

    failure_prob = engine.calculate_failure_probability(sensor_data, ml_prediction)
    print(f"Failure Probability: {failure_prob:.2%}")
