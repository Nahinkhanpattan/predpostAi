import numpy as np
import pandas as pd
from datetime import datetime, timedelta


class SensorDataGenerator:
    def __init__(self, seed=42):
        np.random.seed(seed)
        self.base_temperature = 60.0
        self.base_vibration = 0.02
        self.base_current = 5.0
        self.base_speed = 1800.0

    def generate_normal_data(self, n_samples=1000):
        temperature = np.random.normal(self.base_temperature, 3, n_samples)
        vibration = np.random.normal(self.base_vibration, 0.005, n_samples)
        current = np.random.normal(self.base_current, 0.5, n_samples)
        speed = np.random.normal(self.base_speed, 50, n_samples)
        labels = ['Normal'] * n_samples

        return temperature, vibration, current, speed, labels

    def generate_warning_data(self, n_samples=500):
        temperature = np.random.normal(75, 5, n_samples)
        vibration = np.random.normal(0.05, 0.01, n_samples)
        current = np.random.normal(6.5, 0.8, n_samples)
        speed = np.random.normal(1850, 100, n_samples)
        labels = ['Warning'] * n_samples

        return temperature, vibration, current, speed, labels

    def generate_faulty_data(self, n_samples=300):
        temperature = np.random.normal(90, 8, n_samples)
        vibration = np.random.normal(0.09, 0.02, n_samples)
        current = np.random.normal(8.5, 1.2, n_samples)
        speed = np.random.normal(1650, 150, n_samples)
        labels = ['Faulty'] * n_samples

        return temperature, vibration, current, speed, labels

    def generate_degradation_sequence(self, n_samples=500):
        timestamps = []
        temperature = []
        vibration = []
        current = []
        speed = []
        labels = []

        start_time = datetime.now()

        for i in range(n_samples):
            t = i / n_samples

            if t < 0.6:
                label = 'Normal'
                temp = self.base_temperature + np.random.normal(0, 2)
                vib = self.base_vibration + np.random.normal(0, 0.003)
                curr = self.base_current + np.random.normal(0, 0.3)
                spd = self.base_speed + np.random.normal(0, 30)
            elif t < 0.85:
                label = 'Warning'
                temp = self.base_temperature + (t - 0.6) * 60 + np.random.normal(0, 3)
                vib = self.base_vibration + (t - 0.6) * 0.28 + np.random.normal(0, 0.008)
                curr = self.base_current + (t - 0.6) * 14 + np.random.normal(0, 0.5)
                spd = self.base_speed - (t - 0.6) * 600 + np.random.normal(0, 50)
            else:
                label = 'Faulty'
                temp = 85 + (t - 0.85) * 40 + np.random.normal(0, 5)
                vib = 0.07 + (t - 0.85) * 0.15 + np.random.normal(0, 0.015)
                curr = 8.0 + (t - 0.85) * 5 + np.random.normal(0, 0.8)
                spd = 1650 - (t - 0.85) * 300 + np.random.normal(0, 80)

            timestamps.append(start_time + timedelta(seconds=i))
            temperature.append(max(0, temp))
            vibration.append(max(0, vib))
            current.append(max(0, curr))
            speed.append(max(0, spd))
            labels.append(label)

        return np.array(timestamps), np.array(temperature), np.array(vibration), np.array(current), np.array(speed), labels

    def generate_dataset(self, n_normal=1000, n_warning=500, n_faulty=300):
        temp_list = []
        vib_list = []
        curr_list = []
        speed_list = []
        label_list = []

        temp, vib, curr, spd, lbl = self.generate_normal_data(n_normal)
        temp_list.extend(temp)
        vib_list.extend(vib)
        curr_list.extend(curr)
        speed_list.extend(spd)
        label_list.extend(lbl)

        temp, vib, curr, spd, lbl = self.generate_warning_data(n_warning)
        temp_list.extend(temp)
        vib_list.extend(vib)
        curr_list.extend(curr)
        speed_list.extend(spd)
        label_list.extend(lbl)

        temp, vib, curr, spd, lbl = self.generate_faulty_data(n_faulty)
        temp_list.extend(temp)
        vib_list.extend(vib)
        curr_list.extend(curr)
        speed_list.extend(spd)
        label_list.extend(lbl)

        df = pd.DataFrame({
            'temperature': temp_list,
            'vibration': vib_list,
            'current': curr_list,
            'speed': speed_list,
            'label': label_list
        })

        df = df.sample(frac=1).reset_index(drop=True)

        return df

    def save_to_csv(self, df, filename='sensor_data.csv'):
        df.to_csv(filename, index=False)
        print(f"Dataset saved to {filename}")


if __name__ == "__main__":
    generator = SensorDataGenerator()

    df = generator.generate_dataset(n_normal=2000, n_warning=800, n_faulty=500)
    print("Generated dataset shape:", df.shape)
    print("\nClass distribution:")
    print(df['label'].value_counts())
    print("\nFirst few rows:")
    print(df.head())

    generator.save_to_csv(df, 'training_data.csv')

    timestamps, temp, vib, curr, spd, labels = generator.generate_degradation_sequence(500)
    degradation_df = pd.DataFrame({
        'timestamp': timestamps,
        'temperature': temp,
        'vibration': vib,
        'current': curr,
        'speed': spd,
        'label': labels
    })
    generator.save_to_csv(degradation_df, 'degradation_sequence.csv')
    print("\nDegradation sequence saved.")
