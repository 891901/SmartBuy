"""
test_predictions.py
===================
Tests non-leaking ML price predictions and BUY/WAIT/AVOID decision outputs.
"""

from ml_engine import ml_engine

def test_predictions():
    print("="*65)
    print("TESTING SMARTBUY ML PREDICTION & DECISION ENGINE")
    print("="*65)

    test_cases = [
        # Electronics
        ("Electronics", "Apple iPhone 15 (128GB)", 64999.0, 79900.0, "Apple", "Smartphones & Mobile"),
        ("Electronics", "Sony WH-1000XM5 Wireless Headphones", 26990.0, 34990.0, "Sony", "Audio & Sound"),
        ("Electronics", "Dell Inspiron 15 Core i5 Laptop", 52990.0, 64990.0, "Dell", "Laptops & Computers"),
        # Food & Mandi
        ("Food", "Fresh Red Onion (Nashik)", 2150.0, 2600.0, "Nashik APMC", "Fresh Vegetables"),
        ("Food", "Sharbati Wheat (Khanna Mandi)", 2550.0, 3100.0, "Khanna APMC", "Grains & Pulses"),
        ("Food", "Hybrid Tomato (Kolar APMC)", 1850.0, 2400.0, "Kolar APMC", "Fresh Vegetables"),
        # Cosmetics
        ("Cosmetics", "DermaGlow SPF 50 Gel Sunscreen", 349.0, 499.0, "DermaGlow", "Sun Care & SPF"),
        ("Cosmetics", "20% Vitamin C Radiance Serum", 449.0, 699.0, "DermaGlow", "Serums & Treatments"),
        ("Cosmetics", "Ceramide Deep Repair Night Cream", 325.0, 450.0, "DermaGlow", "Moisturizers & Creams")
    ]

    for cat, name, curr_p, mrp, brand, subcat in test_cases:
        fair_p = ml_engine.predict_fair_price(cat, curr_p, mrp_or_max=mrp, brand=brand, subcategory=subcat)
        eval_res = ml_engine.evaluate_deal(cat, curr_p, fair_p, mrp_or_max=mrp)
        diff_pct = round(((curr_p - fair_p) / fair_p) * 100, 1)
        
        print(f"\n[{cat}] {name}")
        print(f"  Live Market: ₹{curr_p:,.0f} | List/MRP: ₹{mrp:,.0f}")
        print(f"  ML Fair Valuation: ₹{fair_p:,.0f} (Diff: {diff_pct:+}%)")
        print(f"  Band: ₹{eval_res['fair_price_low']:,.0f} - ₹{eval_res['fair_price_high']:,.0f}")
        print(f"  Verdict: {eval_res['decision']} ({eval_res['decision_score']}% confidence)")
        assert fair_p > 0, "Fair price should be greater than 0"
        assert eval_res['decision'] in ['BUY', 'WAIT', 'AVOID']

    print("\n" + "="*65)
    print("✓ All prediction & evaluation tests passed!")
    print("="*65)

if __name__ == '__main__':
    test_predictions()
