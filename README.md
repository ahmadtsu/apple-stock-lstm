# Apple Stock Price Prediction — Time Series Forecasting

A time series forecasting model using stacked Bidirectional LSTMs 
to predict Apple (AAPL) stock closing prices.

## Dataset
- **Source**: Apple stock historical data (CSV)
- **Size**: 1,490 daily closing prices
- **Period**: February 2019 onwards
- **Split**: First 1,200 samples for training, rest for validation

## Model Architecture
Bidirectional LSTM(64, return_sequences=True)
→ Bidirectional LSTM(64)
→ Dense(32, ReLU)
→ Dense(16, ReLU)
→ Dense(1)


## Training Details
| Parameter | Value |
|---|---|
| Window size | 50 |
| Batch size | 32 |
| Epochs | 100 |
| Loss function | Huber |
| Optimizer | Adam |
| Metric | MAE |

## Results
- **Final Validation MAE**: 5.03

## Key Features
- Sliding window dataset construction with shuffle buffering
- Huber loss for robustness against outliers
- GPU-accelerated training (NVIDIA RTX 3060)
- Training history plotted for MAE and Loss

## Tech Stack
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
