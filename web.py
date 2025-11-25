# web.py
import os
import time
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

# reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ---------------------------
# Minimal UI config (keep same look)
# ---------------------------
st.set_page_config(layout="wide")
st.title("📈 Stock Price Predictor App")

# user input same as before
stock = st.text_input("Enter the Stock ID (Ticker)", "GOOG")

# small controls to avoid unwanted retrain / redownload
st.sidebar.header("Run controls")
auto_train_if_missing = st.sidebar.checkbox("Auto-train missing models", value=False)
do_train_button = st.sidebar.button("Train models now")
cache_ttl_minutes = st.sidebar.number_input("Data cache TTL (minutes)", min_value=1, max_value=1440, value=60)

# ---------------------------
# Helpers: safe download + cached fetch
# ---------------------------
@st.cache_data(ttl=60 * 60 * 24)  # default 24h; overwritten below if user changes TTL by rerunning
def fetch_data_cached(ticker, start, end, retries=4, backoff=1.5):
    """
    Fetch using yfinance with retry/backoff. Cached by Streamlit to avoid rate limits.
    """
    last_exc = None
    for attempt in range(retries):
        try:
            df = yf.download(ticker, start=start, end=end, progress=False)
            if df is None or df.empty:
                # return empty DataFrame (caller will handle)
                return pd.DataFrame()
            return df
        except Exception as e:
            last_exc = e
            msg = str(e).lower()
            # simple detection of rate limit; yfinance raises different exceptions depending on environment
            if "rate" in msg or "too many requests" in msg or "429" in msg:
                sleep_t = backoff ** attempt
                time.sleep(sleep_t)
            else:
                # non-rate-limit error -> re-raise
                raise
    # if here, all retries failed
    raise last_exc

def fetch_data(ticker, start, end):
    """
    Wrapper to fetch data; shows user-friendly messages and handles empty results.
    """
    try:
        df = fetch_data_cached(ticker, start, end)
    except Exception as e:
        st.error(f"Failed to download data for {ticker}: {e}")
        return pd.DataFrame()
    if df is None or df.empty:
        st.warning(f"No data returned for ticker '{ticker}'. Check ticker symbol or date range.")
        return pd.DataFrame()
    return df

# ---------------------------
# Load data only when button is pressed (prevents auto-redownloads)
# ---------------------------
if 'google_data' not in st.session_state:
    st.session_state['google_data'] = None

if st.button("Load Data"):
    end = datetime.now()
    start = datetime(end.year - 20, end.month, end.day)
    with st.spinner("Downloading data (may be cached)..."):
        df = fetch_data(stock, start, end)
    if df is None or df.empty:
        st.session_state['google_data'] = None
        st.stop()
    else:
        st.session_state['google_data'] = df
        st.success("Data loaded and cached.")

# allow using cached data if present
google_data = st.session_state.get('google_data')
if google_data is None:
    st.info("No data loaded. Click **Load Data** to download stock history (cached).")
    st.stop()

# show data
st.subheader("📊 Stock Data (head)")
st.write(google_data.head())

# ---------------------------
# Handle possible MultiIndex Close column
# ---------------------------
if isinstance(google_data.columns, pd.MultiIndex):
    if ('Close', stock) in google_data.columns:
        close_col = ('Close', stock)
    else:
        close_candidates = [c for c in google_data.columns if 'close' in str(c).lower()]
        close_col = close_candidates[0] if close_candidates else 'Close'
else:
    close_col = 'Close'

if close_col not in google_data.columns:
    st.error(f"Could not find a Close column. Columns: {list(google_data.columns)}")
    st.stop()

# moving averages and plotting function
google_data['MA_for_250_days'] = google_data[close_col].rolling(250).mean()
google_data['MA_for_200_days'] = google_data[close_col].rolling(200).mean()
google_data['MA_for_100_days'] = google_data[close_col].rolling(100).mean()

def plot_graph(figsize, values, full_data, extra_data=0, extra_dataset=None):
    fig = plt.figure(figsize=figsize)
    plt.plot(values, label='Moving Average')
    plt.plot(full_data[close_col], label='Actual Close Price')
    if extra_data:
        plt.plot(extra_dataset, label='Extra Data')
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title("Stock Price Trends")
    return fig

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("📉 Close Price vs MA (250 days)")
    st.pyplot(plot_graph((10, 4), google_data['MA_for_250_days'], google_data))
    st.subheader("📉 Close Price vs MA (200 days)")
    st.pyplot(plot_graph((10, 4), google_data['MA_for_200_days'], google_data))
with col_b:
    st.subheader("📉 Close Price vs MA (100 days)")
    st.pyplot(plot_graph((10, 4), google_data['MA_for_100_days'], google_data))
    st.subheader("📉 MA (100 days) vs MA (250 days)")
    st.pyplot(plot_graph((10, 4), google_data['MA_for_100_days'], google_data, 1, google_data['MA_for_250_days']))

# ---------------------------
# Prepare data & aligned split
# ---------------------------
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

if len(X_train_un) == 0:
    st.error("No training sequences found (train_count==0). Try reducing lookback or using more history.")
    st.stop()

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
# File paths for saved models
# ---------------------------
LSTM_MODEL_PATH = r"Latest_stock_price_model_lstm.keras"
TCN_MODEL_PATH = r"Latest_stock_price_model_tcn.keras"

# ---------------------------
# Training policy
# ---------------------------
EPOCHS = 60   # keep default; change in code for faster dev
BATCH = 32

# helper to load model if exists
def try_load_model(path):
    if os.path.exists(path):
        try:
            model = tf.keras.models.load_model(path)
            return model
        except Exception as e:
            st.warning(f"Failed to load model at {path}: {e}")
            return None
    return None

# load (cached across reruns if available in session)
if 'lstm_model' not in st.session_state:
    st.session_state['lstm_model'] = try_load_model(LSTM_MODEL_PATH)
if 'tcn_model' not in st.session_state:
    st.session_state['tcn_model'] = try_load_model(TCN_MODEL_PATH)

# decide whether to train now
do_train_now = auto_train_if_missing and (st.session_state['lstm_model'] is None or st.session_state['tcn_model'] is None)
if do_train_button:
    do_train_now = True

if do_train_now:
    # Train LSTM if missing
    if st.session_state['lstm_model'] is None:
        st.info("Training LSTM model...")
        lstm_model = build_lstm((seq_len,1))
        es = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
        rl = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        with st.spinner("Training LSTM... this can take time"):
            try:
                lstm_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH, callbacks=[es, rl], verbose=1)
                lstm_model.save(LSTM_MODEL_PATH)
                st.success("Saved LSTM model.")
                st.session_state['lstm_model'] = lstm_model
            except Exception as e:
                st.error(f"LSTM training failed: {e}")
                st.stop()
    else:
        st.success("✅ Loaded saved LSTM model (from file or session).")

    # Train TCN if missing
    if st.session_state['tcn_model'] is None:
        st.info("Training TCN model...")
        tcn_model = build_tcn((seq_len,1))
        es = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
        rl = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        with st.spinner("Training TCN... this can take time"):
            try:
                tcn_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH, callbacks=[es, rl], verbose=1)
                tcn_model.save(TCN_MODEL_PATH)
                st.success("Saved TCN model.")
                st.session_state['tcn_model'] = tcn_model
            except Exception as e:
                st.error(f"TCN training failed: {e}")
                st.stop()
    else:
        st.success("✅ Loaded saved TCN model (from file or session).")

# if models still missing after attempted auto-train, stop
if st.session_state['lstm_model'] is None or st.session_state['tcn_model'] is None:
    st.warning("Models not available. Use the Train Models button or enable Auto-train in sidebar.")
    st.stop()

lstm_model = st.session_state['lstm_model']
tcn_model = st.session_state['tcn_model']

# ---------------------------
# Evaluate both models on identical test set
# ---------------------------
if len(X_test) == 0:
    st.error("Not enough test sequences to evaluate. Adjust history/lookback.")
    st.stop()

# Predictions (scaled back)
preds_l_scaled = lstm_model.predict(X_test, verbose=0)
preds_l = scaler.inverse_transform(preds_l_scaled).flatten()
preds_t_scaled = tcn_model.predict(X_test, verbose=0)
preds_t = scaler.inverse_transform(preds_t_scaled).flatten()
y_test_inv = scaler.inverse_transform(y_test).flatten()

# metrics
mae_l = mean_absolute_error(y_test_inv, preds_l)
mse_l = mean_squared_error(y_test_inv, preds_l)
rmse_l = np.sqrt(mse_l)
mask_l = y_test_inv != 0
mape_l = np.mean(np.abs((y_test_inv[mask_l] - preds_l[mask_l]) / y_test_inv[mask_l]))*100 if mask_l.sum()>0 else np.nan

mae_t = mean_absolute_error(y_test_inv, preds_t)
mse_t = mean_squared_error(y_test_inv, preds_t)
rmse_t = np.sqrt(mse_t)
mask_t = y_test_inv != 0
mape_t = np.mean(np.abs((y_test_inv[mask_t] - preds_t[mask_t]) / y_test_inv[mask_t]))*100 if mask_t.sum()>0 else np.nan

# show metrics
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
fig = plt.figure(figsize=(12,5))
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
fig_e = plt.figure(figsize=(12,3))
plt.plot(plot_df.index, plot_df['LSTM_abs_err'], label='LSTM abs err', alpha=0.8)
plt.plot(plot_df.index, plot_df['TCN_abs_err'], label='TCN abs err', alpha=0.8)
plt.legend(); plt.xlabel("Date"); plt.ylabel("Absolute Error")
st.pyplot(fig_e)

# ---------------------------
# Future predictions (same 10 business days)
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

figf = plt.figure(figsize=(10,4))
plt.plot(future_df.index, future_df['LSTM'], marker='o', label='LSTM future')
plt.plot(future_df.index, future_df['TCN'], marker='o', label='TCN future')
plt.legend(); plt.xlabel("Date"); plt.ylabel("Predicted Price")
st.pyplot(figf)

st.info("Note: models were trained/evaluated on identical splits and scaler was fit only on training. Use 'Train models' in the sidebar to control training manually. Increase epochs / dilation range if you want to try making TCN stronger.")
