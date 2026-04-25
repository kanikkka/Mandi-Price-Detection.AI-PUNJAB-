"""
lstm_model.py
-------------
LSTM + Attention model — Mandi price predict karta hai.
Input:  Pichle 30 din ka data (features)
Output: Agle 7 din ka price forecast
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout,
    Multiply, Flatten, Activation,
    RepeatVector, Permute, Lambda
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
import joblib
import os

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

def build_lstm_attention_model(n_features, lookback=30, forecast=7):
    """
    LSTM + Attention model build karta hai.

    Architecture:
    Input → LSTM(128) → Dropout → LSTM(64) → Attention → Dense → Output(7)
    """
    inputs = Input(shape=(lookback, n_features), name="price_sequence")

    # ── LSTM Layer 1 — short term patterns ───────────────────────────────────
    x = LSTM(128, return_sequences=True, name="lstm_1")(inputs)
    x = Dropout(0.2, name="dropout_1")(x)

    # ── LSTM Layer 2 — long term patterns ────────────────────────────────────
    x = LSTM(64, return_sequences=True, name="lstm_2")(x)
    x = Dropout(0.2, name="dropout_2")(x)

    # ── Attention Mechanism ───────────────────────────────────────────────────
    # Ye decide karta hai — kaunsa din zyada important tha
    attn_weights = Dense(1, activation="tanh", name="attn_score")(x)
    attn_weights = Flatten(name="attn_flatten")(attn_weights)
    attn_weights = Activation("softmax", name="attn_softmax")(attn_weights)
    attn_weights = RepeatVector(64, name="attn_repeat")(attn_weights)
    attn_weights = Permute([2, 1], name="attn_permute")(attn_weights)

    # Attention apply karo
    context = Multiply(name="attn_context")([x, attn_weights])
    context = Lambda(
        lambda z: tf.reduce_sum(z, axis=1),
        name="attn_sum"
    )(context)

    # ── Dense Layers ──────────────────────────────────────────────────────────
    out = Dense(64, activation="relu", name="dense_1")(context)
    out = Dropout(0.1)(out)
    out = Dense(32, activation="relu", name="dense_2")(out)

    # ── Output — 7 din ka price forecast ─────────────────────────────────────
    output = Dense(forecast, activation="linear", name="price_forecast")(out)

    model = Model(inputs=inputs, outputs=output,
                  name="PunjabiMandi_LSTM_Attention")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="huber",       # Outliers ke liye robust hai
        metrics=["mae"],
    )

    return model


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_model(splits, mandi="Ludhiana", crop="Wheat",
                epochs=100, batch_size=32):
    """
    Model train karta hai given data splits par.
    Returns: trained model + training history
    """
    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val   = splits["X_val"]
    y_val   = splits["y_val"]

    n_features = X_train.shape[2]
    lookback   = X_train.shape[1]
    forecast   = y_train.shape[1]

    print(f"\nBuilding model for {mandi} - {crop}")
    print(f"  Features: {n_features}, Lookback: {lookback} days, "
          f"Forecast: {forecast} days")

    model = build_lstm_attention_model(n_features, lookback, forecast)
    model.summary()

    model_path = os.path.join(MODELS_DIR, f"best_{mandi}_{crop}.h5")

    callbacks = [
        # Overfitting hone par early stop
        EarlyStopping(
            monitor="val_loss", patience=15,
            restore_best_weights=True, verbose=1
        ),
        # Best model save karo
        ModelCheckpoint(
            model_path, monitor="val_loss",
            save_best_only=True, verbose=0
        ),
        # Learning rate reduce karo jab stuck ho
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=7, min_lr=1e-6, verbose=1
        ),
    ]

    print(f"\nTraining started...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"\nModel saved: {model_path}")
    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, splits):
    """
    Model ki accuracy evaluate karta hai test set par.
    Returns: metrics dictionary
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    scaler    = splits["scaler"]
    X_test    = splits["X_test"]
    y_test    = splits["y_test"]
    features  = splits["features"]
    n_feat    = len(features)
    price_idx = features.index("Modal_Price")

    y_pred = model.predict(X_test, verbose=0)

    # Inverse transform — wapas original Rs. mein
    def inverse_price(scaled_prices):
        dummy = np.zeros((len(scaled_prices), n_feat))
        dummy[:, price_idx] = scaled_prices[:, 0]
        return scaler.inverse_transform(dummy)[:, price_idx]

    y_test_rs = np.array([
        inverse_price(y_test[i:i+1]) for i in range(len(y_test))
    ]).squeeze()
    y_pred_rs = np.array([
        inverse_price(y_pred[i:i+1]) for i in range(len(y_pred))
    ]).squeeze()

    mae  = mean_absolute_error(y_test_rs, y_pred_rs)
    rmse = np.sqrt(mean_squared_error(y_test_rs, y_pred_rs))
    mape = np.mean(
        np.abs((y_test_rs - y_pred_rs) / (y_test_rs + 1e-8))
    ) * 100

    # Direction accuracy — price upar/neeche sahi bataya?
    dir_actual = np.sign(np.diff(y_test_rs, axis=1))
    dir_pred   = np.sign(np.diff(y_pred_rs, axis=1))
    dir_acc    = np.mean(dir_actual == dir_pred) * 100

    metrics = {
        "MAE":                  round(mae, 2),
        "RMSE":                 round(rmse, 2),
        "MAPE_%":               round(mape, 2),
        "Direction_Accuracy_%": round(dir_acc, 2),
    }

    print("\n" + "=" * 40)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 40)
    for k, v in metrics.items():
        status = "✓ GOOD" if (
            (k == "MAPE_%"               and v < 5)  or
            (k == "Direction_Accuracy_%" and v > 75) or
            (k == "MAE"                  and v < 150)
        ) else "→ OK"
        unit = "%" if "%" in k else "Rs."
        print(f"  {k}: {v} {unit}  {status}")
    print("=" * 40)

    return metrics, y_test_rs, y_pred_rs


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def predict_next_7_days(model, recent_data, scaler, features):
    """
    Latest data se agle 7 din ka price predict karta hai.
    recent_data: last 30 days ka numpy array (30 x n_features)
    """
    n_feat    = len(features)
    price_idx = features.index("Modal_Price")

    # Normalize
    scaled = scaler.transform(recent_data)
    X      = scaled.reshape(1, len(scaled), n_feat)

    # Predict
    pred_scaled = model.predict(X, verbose=0)[0]

    # Inverse transform
    dummy = np.zeros((len(pred_scaled), n_feat))
    dummy[:, price_idx] = pred_scaled
    pred_prices = scaler.inverse_transform(dummy)[:, price_idx]

    return pred_prices


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.append(".")

    from src.data_collection.agmarknet_scraper import generate_synthetic_data
    from src.data_collection.external_data import (
        generate_synthetic_parali, generate_cold_storage_data,
        create_festival_calendar
    )
    from src.preprocessing.preprocessor import (
        load_data, engineer_features, create_sequences
    )

    print("Generating data...")
    generate_synthetic_data()
    generate_synthetic_parali()
    generate_cold_storage_data()
    create_festival_calendar()

    prices, parali, cold, fest = load_data()
    df = engineer_features(prices, parali, cold, fest)

    print("\nCreating sequences for Ludhiana - Wheat...")
    splits = create_sequences(df, mandi="Ludhiana", crop="Wheat")

    print("\nTraining model...")
    model, history = train_model(splits, mandi="Ludhiana", crop="Wheat",
                                 epochs=50, batch_size=32)

    print("\nEvaluating model...")
    metrics, y_test, y_pred = evaluate_model(model, splits)
    print("\nTraining complete!")
