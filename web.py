# web.py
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

# ---------------------------
# Minimal UI config (keep same look)
# ---------------------------
st.title("📈 Stock Price Predictor App")

# user input same as before
stock = st.text_input("Enter the Stock ID (Ticker)", "GOOG")

# fetch data (same as before)
end = datetime.now()
start = datetime(end.year - 20, end.month, end.day)
google_data = yf.download(stock, start, end, progress=False)

st.subheader("📊 Stock Data")
st.write(google_data.head())

# handle MultiIndex Close column same as before
if isinstance(google_data.columns, pd.MultiIndex):
    # attempt best guess
    if ('Close', stock) in google_data.columns:
        close_col = ('Close', stock)
    else:
        close_candidates = [c for c in google_data.columns if 'close' in str(c).lower()]
        close_col = close_candidates[0] if close_candidates else 'Close'
else:
    close_col = 'Close'

# moving averages and plotting function (same look)
google_data['MA_for_250_days'] = google_data[close_col].rolling(250).mean()
google_data['MA_for_200_days'] = google_data[close_col].rolling(200).mean()
google_data['MA_for_100_days'] = google_data[close_col].rolling(100).mean()

def plot_graph(figsize, values, full_data, extra_data=0, extra_dataset=None):
    fig = plt.figure(figsize=figsize)
    plt.plot(values, 'orange', label='Moving Average')
    plt.plot(full_data[close_col], 'b', label='Actual Close Price')
    if extra_data:
        plt.plot(extra_dataset, 'g', label='Extra Data')
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title("Stock Price Trends")
    return fig

st.subheader("📉 Close Price vs MA (250 days)")
st.pyplot(plot_graph((15, 6), google_data['MA_for_250_days'], google_data))
st.subheader("📉 Close Price vs MA (200 days)")
st.pyplot(plot_graph((15, 6), google_data['MA_for_200_days'], google_data))
st.subheader("📉 Close Price vs MA (100 days)")
st.pyplot(plot_graph((15, 6), google_data['MA_for_100_days'], google_data))
st.subheader("📉 MA (100 days) vs MA (250 days)")
st.pyplot(plot_graph((15, 6), google_data['MA_for_100_days'], google_data, 1, google_data['MA_for_250_days']))

# ---------------------------
# Prepare data & aligned split
# ---------------------------
# keep the same splitting logic you used earlier (70% rows)
N_rows = len(google_data)
splitting_len = int(N_rows * 0.7)

# ensure we have enough rows
lookback = 100  # same as original LSTM lookback
if N_rows < (lookback + 10):
    st.error("Not enough historical rows for chosen lookback. Reduce lookback or increase history.")
    st.stop()

# obtain close series and numpy values
close_series_full = google_data[close_col].dropna()
values = close_series_full.values  # numpy array
dates_index = google_data.index

# function to create unscaled sequences (targets align to row positions)
def create_unscaled_sequences(arr, seq_len):
    X, y = [], []
    for i in range(seq_len, len(arr)):
        X.append(arr[i-seq_len:i].reshape(seq_len,1))
        y.append(arr[i])
    return np.array(X), np.array(y)

seq_len = lookback
X_all_un, y_all_un = create_unscaled_sequences(values, seq_len)
total_sequences = len(X_all_un)

# align train_count to splitting_len in raw-row space
train_count = max(0, splitting_len - seq_len)
train_count = min(train_count, total_sequences)
remaining = total_sequences - train_count
val_count = int(remaining * 0.5)
test_count = remaining - val_count

# slices
X_train_un = X_all_un[:train_count]
y_train_un = y_all_un[:train_count]
X_val_un = X_all_un[train_count:train_count+val_count]
y_val_un = y_all_un[train_count:train_count+val_count]
X_test_un = X_all_un[train_count+val_count:]
y_test_un = y_all_un[train_count+val_count:]

st.write(f"Sequence dataset: total={total_sequences}, train={len(X_train_un)}, val={len(X_val_un)}, test={len(X_test_un)}")

# map test sequences to dates (for plotting)
test_start_seq = train_count + val_count
test_start_row = seq_len + test_start_seq
test_dates = dates_index[test_start_row : test_start_row + len(y_test_un)]

# ---------------------------
# Scale ONLY on training data (to avoid leakage)
# ---------------------------
scaler = MinMaxScaler(feature_range=(0,1))
# fit on flattened windows + targets from training set
train_flat = np.vstack([X_train_un.reshape(-1,1), y_train_un.reshape(-1,1)])
scaler.fit(train_flat)

def scale_un(X_un, y_un, scaler):
    n = X_un.shape[0]
    Xs = scaler.transform(X_un.reshape(-1,1)).reshape(n, seq_len, 1)
    ys = scaler.transform(y_un.reshape(-1,1))
    return Xs, ys

X_train, y_train = scale_un(X_train_un, y_train_un, scaler)
X_val, y_val = scale_un(X_val_un, y_val_un, scaler)
X_test, y_test = scale_un(X_test_un, y_test_un, scaler)

# ---------------------------
# Model builder functions (tuned TCN)
# ---------------------------
def build_lstm(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.12),
        layers.LSTM(64),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='linear')
    ])
    model.compile(optimizer=optimizers.Adam(learning_rate=5e-4), loss='mse', metrics=['mae'])
    return model

def build_tcn(input_shape):
    inputs = layers.Input(shape=input_shape)
    x = inputs
    # stronger TCN: more dilations and more filters
    dilations = (1,2,4,8,16)
    n_filters = 128
    for d in dilations:
        conv = layers.Conv1D(filters=n_filters, kernel_size=3, dilation_rate=d, padding='causal', activation='relu')(x)
        conv = layers.SpatialDropout1D(0.08)(conv)
        if x.shape[-1] != n_filters:
            res = layers.Conv1D(n_filters, kernel_size=1, padding='same')(x)
        else:
            res = x
        x = layers.Add()([conv, res])
        x = layers.Activation('relu')(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(1, activation='linear')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer=optimizers.Adam(learning_rate=5e-4), loss='mse', metrics=['mae'])
    return model

# ---------------------------
# File paths for saved models (same-simple UI)
# ---------------------------
LSTM_MODEL_PATH = r"Latest_stock_price_model_lstm.keras"
TCN_MODEL_PATH = r"Latest_stock_price_model_tcn.keras"

# ---------------------------
# Training policy: auto-train if model missing (no sliders)
# ---------------------------
auto_train_if_missing = True  # we will train models automatically if missing

# small training hyperparams (fixed)
EPOCHS = 60   # you can reduce to 20 for quick tests
BATCH = 32

# ---------------------------
# Load or train LSTM
# ---------------------------
lstm_model = None
if os.path.exists(LSTM_MODEL_PATH):
    try:
        lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
        st.success("✅ Loaded saved LSTM model.")
    except Exception as e:
        st.warning(f"Failed to load LSTM model: {e}. Will retrain.")
        lstm_model = None

if lstm_model is None:
    if auto_train_if_missing:
        st.info("Training LSTM model (this runs automatically because model is missing)...")
        lstm_model = build_lstm((seq_len,1))
        es = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
        rl = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        with st.spinner("Training LSTM..."):
            lstm_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH, callbacks=[es, rl], verbose=1)
        try:
            lstm_model.save(LSTM_MODEL_PATH)
            st.success("Saved LSTM model.")
        except Exception as e:
            st.warning(f"Could not save LSTM model: {e}")
    else:
        st.error("LSTM model missing and auto-train disabled.")
        st.stop()

# ---------------------------
# Load or train TCN
# ---------------------------
tcn_model = None
if os.path.exists(TCN_MODEL_PATH):
    try:
        tcn_model = tf.keras.models.load_model(TCN_MODEL_PATH)
        st.success("✅ Loaded saved TCN model.")
    except Exception as e:
        st.warning(f"Failed to load TCN model: {e}. Will retrain.")
        tcn_model = None

if tcn_model is None:
    if auto_train_if_missing:
        st.info("Training TCN model (this runs automatically because model is missing)...")
        tcn_model = build_tcn((seq_len,1))
        es = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
        rl = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        with st.spinner("Training TCN..."):
            tcn_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH, callbacks=[es, rl], verbose=1)
        try:
            tcn_model.save(TCN_MODEL_PATH)
            st.success("Saved TCN model.")
        except Exception as e:
            st.warning(f"Could not save TCN model: {e}")
    else:
        st.error("TCN model missing and auto-train disabled.")
        st.stop()

# ---------------------------
# Evaluate both models on identical test set
# ---------------------------
if len(X_test) == 0:
    st.error("Not enough test sequences to evaluate. Adjust history/lookback.")
    st.stop()

# LSTM predictions
preds_l_scaled = lstm_model.predict(X_test)
preds_l = scaler.inverse_transform(preds_l_scaled).flatten()
# TCN predictions
preds_t_scaled = tcn_model.predict(X_test)
preds_t = scaler.inverse_transform(preds_t_scaled).flatten()
# ground truth
y_test_inv = scaler.inverse_transform(y_test).flatten()

# metrics
mae_l = mean_absolute_error(y_test_inv, preds_l)
mse_l = mean_squared_error(y_test_inv, preds_l)
rmse_l = np.sqrt(mse_l)
mask = y_test_inv != 0
mape_l = np.mean(np.abs((y_test_inv[mask] - preds_l[mask]) / y_test_inv[mask]))*100 if mask.sum()>0 else np.nan

mae_t = mean_absolute_error(y_test_inv, preds_t)
mse_t = mean_squared_error(y_test_inv, preds_t)
rmse_t = np.sqrt(mse_t)
mask = y_test_inv != 0
mape_t = np.mean(np.abs((y_test_inv[mask] - preds_t[mask]) / y_test_inv[mask]))*100 if mask.sum()>0 else np.nan

# show metrics (same UI style as LSTM earlier)
st.subheader("📌 Error Metrics — LSTM vs TCN")
col1, col2, col3, col4 = st.columns(4)
col1.metric("LSTM RMSE", f"{rmse_l:.4f}")
col2.metric("TCN RMSE", f"{rmse_t:.4f}")
col3.metric("LSTM MAPE", f"{mape_l:.2f}%")
col4.metric("TCN MAPE", f"{mape_t:.2f}%")

# winner
winner_rmse = "LSTM" if rmse_l < rmse_t else "TCN"
winner_mape = "LSTM" if mape_l < mape_t else "TCN"
st.success(f"Winner by RMSE: {winner_rmse}   |   Winner by MAPE: {winner_mape}")

# prepare plotting DataFrame aligned to original dates
plot_index = test_dates[:len(y_test_inv)]
plot_df = pd.DataFrame({
    'Actual': y_test_inv,
    'LSTM_Pred': preds_l,
    'TCN_Pred': preds_t
}, index=plot_index)

st.subheader("📊 Original vs Predicted (test set)")
st.write(plot_df.head(50))

# plot actual vs preds
st.subheader("📉 Actual Close Price vs Predicted Close Price (LSTM & TCN)")
fig = plt.figure(figsize=(15,6))
plt.plot(plot_df.index, plot_df['Actual'], label='Actual', linewidth=2)
plt.plot(plot_df.index, plot_df['LSTM_Pred'], label='LSTM Prediction')
plt.plot(plot_df.index, plot_df['TCN_Pred'], label='TCN Prediction')
plt.xlabel("Date"); plt.ylabel("Stock Price"); plt.title(f"Stock Price Prediction for {stock}")
plt.legend()
st.pyplot(fig)

# Error time plots (for TCN and LSTM)
plot_df['LSTM_abs_err'] = np.abs(plot_df['Actual'] - plot_df['LSTM_Pred'])
plot_df['TCN_abs_err'] = np.abs(plot_df['Actual'] - plot_df['TCN_Pred'])

st.subheader("📈 Absolute Error Over Time")
fig_e = plt.figure(figsize=(15,4))
plt.plot(plot_df.index, plot_df['LSTM_abs_err'], label='LSTM abs err', alpha=0.8)
plt.plot(plot_df.index, plot_df['TCN_abs_err'], label='TCN abs err', alpha=0.8)
plt.legend(); plt.xlabel("Date"); plt.ylabel("Absolute Error")
st.pyplot(fig_e)

# ---------------------------
# Future predictions (same 10 days as original)
# ---------------------------
N_future_days = 10
last_seq = values[-seq_len:].reshape(seq_len,1)
last_seq_scaled = scaler.transform(last_seq).reshape(seq_len,1)

def predict_future(model, seq_scaled, days, scaler):
    seq = seq_scaled.copy()
    preds = []
    for _ in range(days):
        inp = seq.reshape(1, seq.shape[0], 1)
        p = model.predict(inp, verbose=0)
        preds.append(p[0,0])
        seq = np.append(seq[1:], [[p[0,0]]], axis=0)
    preds = np.array(preds).reshape(-1,1)
    return scaler.inverse_transform(preds).flatten()

future_dates = pd.date_range(start=google_data.index[-1] + timedelta(days=1), periods=N_future_days, freq='B')

st.subheader("📅 Future Stock Price Prediction (10 business days)")
f_l = predict_future(lstm_model, last_seq_scaled, N_future_days, scaler)
f_t = predict_future(tcn_model, last_seq_scaled, N_future_days, scaler)

future_df = pd.DataFrame({'LSTM': f_l, 'TCN': f_t}, index=future_dates)
st.write(future_df)

figf = plt.figure(figsize=(10,5))
plt.plot(future_df.index, future_df['LSTM'], marker='o', label='LSTM future')
plt.plot(future_df.index, future_df['TCN'], marker='o', label='TCN future')
plt.legend(); plt.xlabel("Date"); plt.ylabel("Predicted Price")
st.pyplot(figf)

st.info("Note: models were trained/evaluated on identical splits and scaler was fit only on training. TCN was given a stronger configuration. If TCN still doesn't beat LSTM, try increasing epochs, dilation range, or model capacity (outside this minimal UI).")
