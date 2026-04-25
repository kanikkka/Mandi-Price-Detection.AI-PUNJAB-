"""
run.py — PunjabiMandi.AI Main Runner
-------------------------------------
Ye script sab kuch ek saath run karta hai:
1. Data generate karta hai
2. Model train karta hai  
3. Evaluation karta hai
"""

import sys, os
sys.path.append(".")

def main():
    print("=" * 60)
    print("   PunjabiMandi.AI — Complete Pipeline")
    print("=" * 60)

    # ── Step 1: Data Collection ───────────────────────────────────
    print("\n[STEP 1/4] Data Collection...")
    from src.data_collection.agmarknet_scraper import generate_synthetic_data
    from src.data_collection.external_data import (
        generate_synthetic_parali,
        generate_cold_storage_data,
        create_festival_calendar,
    )
    generate_synthetic_data()
    generate_synthetic_parali()
    generate_cold_storage_data()
    create_festival_calendar()
    print("Data collection complete!")

    # ── Step 2: Preprocessing ─────────────────────────────────────
    print("\n[STEP 2/4] Data Preprocessing...")
    from src.preprocessing.preprocessor import (
        load_data, engineer_features, create_sequences
    )
    prices, parali, cold, fest = load_data()
    df = engineer_features(prices, parali, cold, fest)

    # Save master features
    df.to_csv("data/processed/master_features.csv", index=False)
    print(f"Master features saved. Shape: {df.shape}")

    # ── Step 3: Model Training ────────────────────────────────────
    print("\n[STEP 3/4] Model Training...")
    from src.model.lstm_model import train_model, evaluate_model

    # Ludhiana - Wheat ke liye train karo
    splits = create_sequences(df, mandi="Ludhiana", crop="Wheat")
    model, history = train_model(
        splits, mandi="Ludhiana", crop="Wheat",
        epochs=50, batch_size=32
    )

    # ── Step 4: Evaluation ────────────────────────────────────────
    print("\n[STEP 4/4] Model Evaluation...")
    metrics, y_test, y_pred = evaluate_model(model, splits)

    # Recommendation test
    from src.recommendation.recommendation import get_recommendation
    sample_forecast = [2120, 2160, 2200, 2240, 2210, 2180, 2150]
    rec = get_recommendation(sample_forecast, today_price=2100,
                             home_mandi="Ludhiana", qty_qtl=50)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"\n  MAE:       Rs. {metrics['MAE']}")
    print(f"  MAPE:      {metrics['MAPE_%']}%")
    print(f"  Direction: {metrics['Direction_Accuracy_%']}% accurate")
    print(f"\n  Sample Recommendation:")
    print(f"  Action:  {rec['action']}")
    print(f"  Advice:  {rec['advice_hindi']}")
    print(f"  Gain:    Rs. {rec['potential_gain']}")
    print("\n" + "=" * 60)
    print("  Ab dashboard chalao:")
    print("  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
