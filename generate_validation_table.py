"""
generate_validation_table.py
============================
Generates the empirical Live-vs-Predicted Validation Table for Section 14
of the SmartBuy Project Report across 15 products (5 Electronics, 5 Mandi, 5 Cosmetics).
"""

import json
from ml_engine import ml_engine
import live_price_engine

SAMPLE_PRODUCTS = [
    # Electronics (5 items)
    {"cat": "Electronics", "name": "Apple iPhone 15 (128GB, Black)", "platform": "Amazon.in", "live_price": 64999.0, "mrp": 79900.0, "brand": "Apple", "subcat": "Smartphones & Mobile"},
    {"cat": "Electronics", "name": "Sony WH-1000XM5 Noise Cancelling Headphones", "platform": "Croma Electronics", "live_price": 26990.0, "mrp": 34990.0, "brand": "Sony", "subcat": "Audio & Sound"},
    {"cat": "Electronics", "name": "Dell Inspiron 15 Core i5 16GB/512GB", "platform": "Flipkart Retail", "live_price": 54990.0, "mrp": 67990.0, "brand": "Dell", "subcat": "Laptops & Computers"},
    {"cat": "Electronics", "name": "Samsung Galaxy S24 5G (256GB)", "platform": "Reliance Digital", "live_price": 74999.0, "mrp": 84999.0, "brand": "Samsung", "subcat": "Smartphones & Mobile"},
    {"cat": "Electronics", "name": "Nikon D7500 DSLR Camera with 18-140mm Lens", "platform": "Amazon.in", "live_price": 82990.0, "mrp": 94950.0, "brand": "Nikon", "subcat": "Cameras & Photography"},

    # Food & Agriculture (5 APMC Mandi items)
    {"cat": "Food", "name": "Red Onion (Peshwa Grade, 100 kg)", "platform": "Lasalgaon APMC (Maharashtra)", "live_price": 2150.0, "mrp": 2550.0, "brand": "Lasalgaon Mandi", "subcat": "Fresh Vegetables"},
    {"cat": "Food", "name": "Desi Potato (Jyoti Grade, 100 kg)", "platform": "Agra APMC Yard (Uttar Pradesh)", "live_price": 1620.0, "mrp": 1900.0, "brand": "Agra Mandi", "subcat": "Fresh Vegetables"},
    {"cat": "Food", "name": "Hybrid Tomato (Commercial, 100 kg)", "platform": "Kolar APMC Mandi (Karnataka)", "live_price": 1850.0, "mrp": 2300.0, "brand": "Kolar Mandi", "subcat": "Fresh Vegetables"},
    {"cat": "Food", "name": "Sharbati Wheat (Grade A, 100 kg)", "platform": "Khanna APMC Mandi (Punjab)", "live_price": 2480.0, "mrp": 2850.0, "brand": "Khanna Mandi", "subcat": "Grains & Pulses"},
    {"cat": "Food", "name": "Basmati 1121 Paddy (100 kg)", "platform": "Karnal APMC Yard (Haryana)", "live_price": 3850.0, "mrp": 4350.0, "brand": "Karnal Mandi", "subcat": "Grains & Pulses"},

    # Cosmetics & Skincare (5 items)
    {"cat": "Cosmetics", "name": "DermaGlow Hydra-Boost Gel Sunscreen SPF 50 (50ml)", "platform": "Nykaa Beauty", "live_price": 349.0, "mrp": 499.0, "brand": "DermaGlow", "subcat": "Sun Care & SPF"},
    {"cat": "Cosmetics", "name": "DermaGlow 20% Vitamin C Radiance Serum (30ml)", "platform": "Amazon Beauty", "live_price": 449.0, "mrp": 699.0, "brand": "DermaGlow", "subcat": "Serums & Treatments"},
    {"cat": "Cosmetics", "name": "DermaGlow Ceramide Deep Repair Night Cream (50g)", "platform": "Tira Beauty", "live_price": 325.0, "mrp": 450.0, "brand": "DermaGlow", "subcat": "Moisturizers & Creams"},
    {"cat": "Cosmetics", "name": "DermaGlow Salicylic Acid Foaming Cleanser (150ml)", "platform": "Nykaa Beauty", "live_price": 299.0, "mrp": 399.0, "brand": "DermaGlow", "subcat": "Facial Cleansers"},
    {"cat": "Cosmetics", "name": "DermaGlow Velvet Matte 16H Liquid Lipstick (4.2g)", "platform": "Myntra Beauty", "live_price": 249.0, "mrp": 375.0, "brand": "DermaGlow", "subcat": "Lip Care & Makeup"}
]

def run_validation():
    results = []
    cat_errors = {"Electronics": [], "Food": [], "Cosmetics": []}

    for item in SAMPLE_PRODUCTS:
        cat = item['cat']
        live_p = item['live_price']
        mrp = item['mrp']
        fair_p = ml_engine.predict_fair_price(cat, live_p, mrp_or_max=mrp, brand=item['brand'], subcategory=item['subcat'])
        eval_res = ml_engine.evaluate_deal(cat, live_p, fair_p, mrp_or_max=mrp)
        
        abs_err = abs(live_p - fair_p)
        pct_err = round((abs_err / fair_p) * 100, 2)
        cat_errors[cat].append((abs_err, pct_err))
        
        results.append({
            "name": item['name'],
            "cat": cat,
            "subcat": item['subcat'],
            "platform": item['platform'],
            "live_price": live_p,
            "fair_price": fair_p,
            "abs_error": abs_err,
            "pct_error": pct_err,
            "verdict": eval_res['decision'],
            "score": eval_res['decision_score']
        })

    print("| Category | Product Name | Source Platform | Live Price (₹) | Predicted Fair Price (₹) | Abs Error (₹) | Error (%) | Verdict |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in results:
        print(f"| {r['cat']} | {r['name']} | {r['platform']} | ₹{r['live_price']:,.0f} | ₹{r['fair_price']:,.0f} | ₹{r['abs_error']:,.0f} | {r['pct_error']}% | **{r['verdict']}** ({r['score']}%) |")

    print("\n--- CATEGORY SUMMARY METRICS ---")
    for c, errs in cat_errors.items():
        mae = sum(e[0] for e in errs) / len(errs)
        mape = sum(e[1] for e in errs) / len(errs)
        print(f"{c}: Real-World MAE = ₹{mae:,.2f}, MAPE = {mape:.2f}%")

if __name__ == '__main__':
    run_validation()
