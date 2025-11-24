# web_tcn.py
import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

st.set_page_config(layout="wide", page_title="Stock Price Predictor (TCN)")

st.title("📈 Stock Price Predictor — TCN version")

# ---------------------------
# User Inputs
# ---------------------------
stock = st.text_input("Enter the Stock Ticker", "GOOG")
history_years = st.number_input("Years of history to load", min_value=1, max_value=30, value=20)
lookback = st.number_input("Sequence length / lookback (days)", min_value=10, max_value=500, value=100)
train_fraction = st.slider("Train fraction", 0.5, 0.9, 0.7)
MODEL_PATH = st.text_input("Model save path", "tcn_stock_model.keras")

# ---------------------------
# Helper functions
# ---------------------------
def download_stock(ticker, years):
    end = datetime.now()
    start = datetime(end.year - years, end.month, end.day)
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise RuntimeError("No data downloaded — check the ticker symbol or internet connection.")
    # handle MultiIndex (yfinance may return MultiIndex when using certain options)
    if isinstance(df.columns, pd.MultiIndex):
        # try to find 'Close' column name
        if ('Close', ticker) in df.columns:
            df.columns = df.columns.droplevel(0)
            df.rename(columns={ticker: 'Close'}, inplace=True)
        else:
            # fallback: pick the first 'Close' like column
            close_cols = [c for c in df.columns if c[0].lower() == "close" or c[1].lower() == "close"]
            if close_cols:
                df = df[close_cols].copy()
                df.columns = ['Close']
            else:
                # as last resort, try to find a numeric column and use it
                df.columns = [str(c) for c in df.columns]
    return df

def plot_graph(figsize, values, full_data, extra_data=0, extra_dataset=None, title=""):
    fig = plt.figure(figsize=figsize)
    plt.plot(values, label='Moving Average' if title=="" else title)
    plt.plot(full_data['Close'], 'b', label='Actual Close Price')
    if extra_data:
        plt.plot(extra_dataset, 'g', label='Extra Data')
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Price")
    return fig

def create_sequences(series_values, seq_len):
    """
    series_values: numpy array shape (n, 1)
    returns X (samples, seq_len, 1) and y (samples, 1)
    """
    X, y = [], []
    for i in range(seq_len, len(series_values)):
        X.append(series_values[i - seq_len:i])
        y.append(series_values[i])
    X = np.array(X)
    y = np.array(y)
    return X, y

def build_tcn_model(input_shape, n_filters=64, kernel_size=3, dilations=(1,2,4,8), dropout=0.1):
    """
    Build a small TCN-like network using causal Conv1D, residual connections, and dilation.
    """
    inputs = layers.Input(shape=input_shape)  # (seq_len, 1)
    x = inputs
    for d in dilations:
        # Causal Conv: use padding='causal'
        conv = layers.Conv1D(filters=n_filters, kernel_size=kernel_size, dilation_rate=d,
                             padding='causal', activation='relu')(x)
        conv = layers.SpatialDropout1D(dropout)(conv)
        # 1x1 conv for residual connection if channel dims differ
        if x.shape[-1] != n_filters:
            res = layers.Conv1D(n_filters, kernel_size=1, padding='same')(x)
        else:
            res = x
        x = layers.Add()([conv, res])
        x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(1, activation='linear')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss='mse', metrics=['mae'])
    return model

def train_model(model, X_train, y_train, X_val, y_val, save_path, epochs=30, batch_size=32):
    es = callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    rl = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=epochs, batch_size=batch_size, callbacks=[es, rl], verbose=1)
    model.save(save_path)
    return history

def predict_future(model, last_sequence_scaled, scaler, n_days, seq_len):
    """
    last_sequence_scaled: shape (seq_len, 1)
    returns future prices (n_days,)
    """
    seq = last_sequence_scaled.copy()
    preds_scaled = []
    for _ in range(n_days):
        inp = seq.reshape(1, seq.shape[0], 1)
        p = model.predict(inp, verbose=0)  # shape (1,1)
        preds_scaled.append(p[0,0])
        # shift and append
        seq = np.append(seq[1:], [[p[0,0]]], axis=0)
    preds_scaled = np.array(preds_scaled).reshape(-1,1)
    preds = scaler.inverse_transform(preds_scaled).flatten()
    return preds

# ---------------------------
# Main app logic
# ---------------------------
try:
    df = download_stock(stock, int(history_years))
except Exception as e:
    st.error(f"Failed to download data: {e}")
    st.stop()

# Ensure df has Close column
if 'Close' not in df.columns:
    # try to find a numeric column to use as Close
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.error("Downloaded data doesn't contain numeric columns.")
        st.stop()
    else:
        df['Close'] = df[numeric_cols[0]]

st.subheader("📊 Stock Data (head)")
st.write(df.head())

# Moving averages
df['MA_250'] = df['Close'].rolling(250).mean()
df['MA_200'] = df['Close'].rolling(200).mean()
df['MA_100'] = df['Close'].rolling(100).mean()

# Plot MAs
st.subheader("📉 Close Price vs Moving Averages")
st.pyplot(plot_graph((12,5), df['MA_250'], df, 0))
st.pyplot(plot_graph((12,5), df['MA_200'], df, 0))
st.pyplot(plot_graph((12,5), df['MA_100'], df, 0))
st.pyplot(plot_graph((12,5), df['MA_100'], df, 1, df['MA_250']))

# Prepare dataset
close_series = df['Close'].dropna()
splitting_len = int(len(close_series) * train_fraction)

# x_test for your original UI (like before)
x_test = pd.DataFrame(close_series[splitting_len:])

scaler = MinMaxScaler(feature_range=(0,1))
# We'll fit scaler on entire dataset for stable scaling (common approach)
scaled_all = scaler.fit_transform(close_series.values.reshape(-1,1))

seq_len = int(lookback)
X_all, y_all = create_sequences(scaled_all, seq_len)

# split train/val/test using indices consistent with splitting_len
train_samples = max(1, int(len(X_all) * train_fraction))
X_train = X_all[:train_samples]
y_train = y_all[:train_samples]
X_val = X_all[train_samples:train_samples + int(len(X_all) * (1 - train_fraction)/2)]
y_val = y_all[train_samples:train_samples + int(len(X_all) * (1 - train_fraction)/2)]
X_test = X_all[train_samples + int(len(X_all) * (1 - train_fraction)/2):]
y_test = y_all[train_samples + int(len(X_all) * (1 - train_fraction)/2):]

st.write(f"Data split: total sequences={len(X_all)}, train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

# Build or load model
input_shape = (seq_len, 1)
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        st.success("✅ Loaded existing TCN model.")
    except Exception as e:
        st.warning(f"Found model at {MODEL_PATH} but failed to load: {e}. Will rebuild & retrain.")
        model = None

if model is None:
    st.info("No usable model found — building a new TCN model and training it (this may take a few minutes).")
    model = build_tcn_model(input_shape, n_filters=64, kernel_size=3, dilations=(1,2,4,8), dropout=0.12)
    st.write(model.summary())
    # train (use smaller epochs to avoid long trains in Streamlit)
    epochs = st.slider("Epochs for training (if training now)", 5, 200, 30)
    batch_size = st.selectbox("Batch size", options=[16, 32, 64], index=1)
    with st.spinner("Training model..."):
        history = train_model(model, X_train, y_train, X_val, y_val, MODEL_PATH, epochs=epochs, batch_size=batch_size)
    st.success("Model trained and saved.")

# Evaluate / predict on test
if len(X_test) == 0:
    st.warning("Not enough sequences for a test set (reduce lookback or increase data length).")
else:
    preds_scaled = model.predict(X_test)
    inv_preds = scaler.inverse_transform(preds_scaled)
    inv_y_test = scaler.inverse_transform(y_test)

    mae = mean_absolute_error(inv_y_test, inv_preds)
    mse = mean_squared_error(inv_y_test, inv_preds)
    rmse = np.sqrt(mse)
    # safe MAPE calculation (avoid divide by zero)
    mask = inv_y_test != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((inv_y_test[mask] - inv_preds[mask]) / inv_y_test[mask])) * 100
    else:
        mape = np.nan

    st.subheader("📌 Error Metrics (on test set)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{mae:.4f}")
    c2.metric("MSE", f"{mse:.4f}")
    c3.metric("RMSE", f"{rmse:.4f}")
    c4.metric("MAPE", f"{mape:.2f}%" if not np.isnan(mape) else "N/A")

    # Build plotting DataFrame aligned to original dates
    # Compute the index in the original close_series where sequences start: sequence i corresponds to index seq_len + i
    seq_start_idx = seq_len
    indices = close_series.index[seq_start_idx + train_samples + len(X_val): seq_start_idx + train_samples + len(X_val) + len(inv_preds)]
    plotting_df = pd.DataFrame({
        'original_test_data': inv_y_test.flatten(),
        'predictions': inv_preds.flatten()
    }, index=indices)

    plotting_df['absolute_error'] = np.abs(plotting_df['original_test_data'] - plotting_df['predictions'])
    plotting_df['squared_error'] = plotting_df['absolute_error'] ** 2
    plotting_df['percentage_error'] = np.where(plotting_df['original_test_data'] != 0,
                                               (plotting_df['absolute_error'] / plotting_df['original_test_data']) * 100,
                                               np.nan)

    st.subheader("📊 Original vs Predicted Values (sample)")
    st.write(plotting_df.head(20))

    # Plot original vs predicted along the timeline
    st.subheader("📉 Actual Close Price vs Predicted Close Price")
    fig = plt.figure(figsize=(14,6))
    # show historical original up to the start of test
    plt.plot(close_series.index[:seq_start_idx + train_samples + len(X_val)], close_series.values[:seq_start_idx + train_samples + len(X_val)], label='Historical (before test)')
    # plot original test
    plt.plot(plotting_df.index, plotting_df['original_test_data'], label='Original Test')
    plt.plot(plotting_df.index, plotting_df['predictions'], label='Predicted Test')
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    st.pyplot(fig)

    # Error plots
    st.subheader("📈 Error Metrics Over Time")
    fig_e1 = plt.figure(figsize=(14,3))
    plt.plot(plotting_df.index, plotting_df['absolute_error'])
    plt.title("Absolute Error Over Time")
    st.pyplot(fig_e1)

    fig_e2 = plt.figure(figsize=(14,3))
    plt.plot(plotting_df.index, plotting_df['percentage_error'])
    plt.title("Percentage Error Over Time")
    st.pyplot(fig_e2)

# ---------------------------
# Future Predictions
# ---------------------------
N_future_days = st.number_input("Days into future to predict (business days)", min_value=1, max_value=60, value=10)

# prepare last sequence from full scaled_all
if len(scaled_all) < seq_len:
    st.warning("Not enough historical data to generate future predictions. Reduce lookback or add more history.")
else:
    last_seq = scaled_all[-seq_len:]  # shape (seq_len, 1)
    future_preds = predict_future(model, last_seq, scaler, int(N_future_days), seq_len)
    last_date = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=int(N_future_days))  # business days
    future_df = pd.DataFrame({'Predicted Price': future_preds}, index=future_dates)

    st.subheader("📅 Future Stock Price Prediction")
    st.write(future_df)

    st.subheader("📉 Future Stock Price Prediction Plot")
    figf = plt.figure(figsize=(12,5))
    plt.plot(df.index[-(seq_len*2):], df['Close'].values[-(seq_len*2):], label='Recent History')
    plt.plot(future_df.index, future_df['Predicted Price'], marker='o', linestyle='--', label='Future Predictions')
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    st.pyplot(figf)

st.info("Tip: To get reproducible training, set seeds and control epoch/batch choices. This implementation uses a small TCN-style model built with causal Conv1D layers.")
