# pollution_predictor.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import joblib

class AirQualityPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        
    def load_data(self):
        """Simulated air quality dataset"""
        dates = pd.date_range('2020-01-01', '2024-01-01', freq='D')
        data = {
            'date': dates,
            'pm2_5': np.random.normal(35, 15, len(dates)) + 
                     np.sin(np.arange(len(dates)) * 2 * np.pi / 365) * 10,
            'temperature': np.random.normal(20, 5, len(dates)),
            'humidity': np.random.normal(60, 20, len(dates)),
            'wind_speed': np.random.normal(15, 5, len(dates)),
            'traffic_volume': np.random.normal(1000, 300, len(dates)),
            'industrial_activity': np.random.normal(50, 15, len(dates))
        }
        return pd.DataFrame(data)
    
    def create_features(self, df):
        """Create time-based features"""
        df['day_of_year'] = df['date'].dt.dayofyear
        df['month'] = df['date'].dt.month
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        return df
    
    def train_random_forest(self, df):
        """Train Random Forest model"""
        features = ['temperature', 'humidity', 'wind_speed', 
                   'traffic_volume', 'industrial_activity',
                   'day_of_year', 'month', 'day_of_week', 'is_weekend']
        
        X = df[features]
        y = df['pm2_5']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Random Forest - MAE: {mae:.2f}, R2: {r2:.2f}")
        return X_test, y_test, y_pred
    
    def train_lstm_model(self, df):
        """Train LSTM for time series prediction"""
        # Normalize data
        from sklearn.preprocessing import MinMaxScaler
        self.scaler = MinMaxScaler()
        scaled_data = self.scaler.fit_transform(df[['pm2_5']])
        
        # Create sequences
        def create_sequences(data, seq_length):
            X, y = [], []
            for i in range(len(data) - seq_length):
                X.append(data[i:(i + seq_length), 0])
                y.append(data[i + seq_length, 0])
            return np.array(X), np.array(y)
        
        seq_length = 30
        X, y = create_sequences(scaled_data, seq_length)
        
        # Split data
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        # Reshape for LSTM
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
        
        # Build LSTM model
        lstm_model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(seq_length, 1)),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        lstm_model.compile(optimizer='adam', loss='mse')
        
        # Train model
        history = lstm_model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=50,
            validation_data=(X_test, y_test),
            verbose=0
        )
        
        return lstm_model, history, X_test, y_test