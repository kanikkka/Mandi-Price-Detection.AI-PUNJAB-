"""
recommendation.py
-----------------
Price prediction se farmer ke liye actionable advice generate karta hai.
"Becho" ya "Ruko" — simple aur clear!
"""

import numpy as np
from datetime import datetime, timedelta


TRANSPORT_COST = {
    # Ludhiana se distance (Rs. per quintal approximate)
    ("Ludhiana",  "Ludhiana"):  0,
    ("Ludhiana",  "Khanna"):    12,
    ("Ludhiana",  "Amritsar"):  35,
    ("Ludhiana",  "Patiala"):   20,
    ("Ludhiana",  "Jalandhar"): 18,
}


def get_recommendation(predicted_prices, today_price,
                        home_mandi="Ludhiana", qty_qtl=50):
    """
    Predicted prices se farmer ke liye recommendation generate karta hai.

    Parameters:
        predicted_prices : list of 7 predicted prices
        today_price      : aaj ka actual price
        home_mandi       : kisan ki home mandi
        qty_qtl          : kitna maal hai (quintals)

    Returns:
        dict with action, advice, expected_gain, risk_factors
    """
    predicted_prices = list(predicted_prices)
    max_price = max(predicted_prices)
    min_price = min(predicted_prices)
    best_day  = predicted_prices.index(max_price) + 1

    price_change_pct = ((max_price - today_price) / today_price) * 100
    potential_gain   = (max_price - today_price) * qty_qtl

    # ── Decision Logic ────────────────────────────────────────────────────────
    if price_change_pct > 5:
        action     = "RUKO ✅"
        action_en  = "HOLD"
        color      = "green"
        advice_hi  = (f"Daam badh raha hai! {best_day} din baad becho. "
                      f"Best price: Rs. {max_price:.0f}/quintal")
        advice_en  = (f"Prices rising! Best day to sell: Day {best_day}. "
                      f"Expected peak: Rs. {max_price:.0f}")

    elif price_change_pct < -5:
        action     = "ABHI BECHO 🔴"
        action_en  = "SELL NOW"
        color      = "red"
        potential_gain = (today_price - min_price) * qty_qtl  # Loss avoided
        advice_hi  = (f"Daam girne wala hai! Aaj hi becho. "
                      f"7 din baad: Rs. {min_price:.0f}/quintal ho sakta hai")
        advice_en  = (f"Prices falling! Sell today. "
                      f"Expected low: Rs. {min_price:.0f} in {predicted_prices.index(min_price)+1} days")

    else:
        action     = "NEUTRAL 🟡"
        action_en  = "NEUTRAL"
        color      = "orange"
        advice_hi  = (f"Daam stable hai. Storage cost dekh ke decide karo. "
                      f"7 din ka range: Rs. {min_price:.0f} - Rs. {max_price:.0f}")
        advice_en  = (f"Prices stable. Decide based on storage cost. "
                      f"7-day range: Rs. {min_price:.0f} - Rs. {max_price:.0f}")

    # ── Risk Factors ──────────────────────────────────────────────────────────
    risks = _identify_risks(predicted_prices, today_price)

    return {
        "action":          action,
        "action_en":       action_en,
        "color":           color,
        "advice_hindi":    advice_hi,
        "advice_english":  advice_en,
        "today_price":     round(today_price, 0),
        "best_price":      round(max_price, 0),
        "best_day":        best_day,
        "price_change_pct": round(price_change_pct, 1),
        "potential_gain":  round(potential_gain, 0),
        "qty_qtl":         qty_qtl,
        "risk_factors":    risks,
        "7day_forecast":   [round(p, 0) for p in predicted_prices],
    }


def compare_mandis(predicted_by_mandi, today_prices, qty_qtl=50):
    """
    Multiple mandis compare karke best mandi suggest karta hai.
    Transport cost bhi consider karta hai.

    predicted_by_mandi: dict {mandi: [7 day prices]}
    today_prices:       dict {mandi: today's price}
    """
    results = []

    for mandi, prices in predicted_by_mandi.items():
        max_price  = max(prices)
        best_day   = prices.index(max_price) + 1
        trans_cost = TRANSPORT_COST.get(
            ("Ludhiana", mandi), 25)  # default 25 Rs/qtl

        net_price       = max_price - trans_cost
        total_earning   = net_price * qty_qtl
        today_net       = today_prices.get(mandi, max_price) - trans_cost

        results.append({
            "mandi":          mandi,
            "predicted_max":  round(max_price, 0),
            "transport_cost": trans_cost,
            "net_price":      round(net_price, 0),
            "best_day":       best_day,
            "total_earning":  round(total_earning, 0),
            "today_price":    round(today_prices.get(mandi, 0), 0),
        })

    # Net price ke basis par sort karo
    results.sort(key=lambda x: x["net_price"], reverse=True)
    results[0]["recommended"] = True
    for r in results[1:]:
        r["recommended"] = False

    return results


def _identify_risks(predicted_prices, today_price):
    """Price pattern se risks identify karta hai"""
    risks = []

    # High volatility
    std = np.std(predicted_prices)
    if std > today_price * 0.05:
        risks.append("Prices mein zyada fluctuation hai — uncertainty hai")

    # Sharp drop after peak
    max_idx = predicted_prices.index(max(predicted_prices))
    if max_idx < 6:
        post_peak = predicted_prices[max_idx:]
        if len(post_peak) > 1:
            drop = (post_peak[-1] - post_peak[0]) / post_peak[0] * 100
            if drop < -5:
                risks.append(
                    f"Peak ke baad price tezi se girega — Day {max_idx+1} ke baad jaldi becho")

    # All prices below today
    if all(p < today_price for p in predicted_prices):
        risks.append("Poore hafte price aaj se kam rahega — aaj becho!")

    if not risks:
        risks.append("Koi bada risk nahi dikha model ko")

    return risks


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test example
    predicted = [2120, 2160, 2200, 2240, 2210, 2180, 2150]
    today     = 2100

    print("=" * 50)
    print("  RECOMMENDATION ENGINE TEST")
    print("=" * 50)

    rec = get_recommendation(predicted, today,
                             home_mandi="Ludhiana", qty_qtl=50)

    print(f"\nAction:  {rec['action']}")
    print(f"Advice:  {rec['advice_hindi']}")
    print(f"Gain:    Rs. {rec['potential_gain']}")
    print(f"Risks:   {rec['risk_factors']}")

    print("\n--- Multi Mandi Comparison ---")
    mandi_preds = {
        "Ludhiana":  [2120, 2160, 2200, 2240, 2210, 2180, 2150],
        "Khanna":    [2130, 2170, 2220, 2260, 2230, 2200, 2170],
        "Amritsar":  [2110, 2140, 2180, 2220, 2200, 2170, 2140],
        "Patiala":   [2100, 2130, 2160, 2200, 2180, 2150, 2120],
    }
    today_prices = {
        "Ludhiana": 2100, "Khanna": 2080,
        "Amritsar": 2120, "Patiala": 2090
    }

    comparison = compare_mandis(mandi_preds, today_prices, qty_qtl=50)
    for m in comparison:
        flag = "  BEST!" if m["recommended"] else ""
        print(f"  {m['mandi']:12} Net: Rs.{m['net_price']} "
              f"(Transport: Rs.{m['transport_cost']}/qtl){flag}")
