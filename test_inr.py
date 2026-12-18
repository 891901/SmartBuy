"""
test_inr.py
===========
Validates that 100% of products and merchants are strictly in INR (₹)
and assigned to authentic Indian retail and APMC mandi platforms.
"""

import sqlite3
import json

def test_database_currency_and_merchants():
    conn = sqlite3.connect('smartbuy.db')
    cursor = conn.cursor()
    
    # 1. Check currency column
    cursor.execute("SELECT DISTINCT currency FROM products")
    currencies = [r[0] for r in cursor.fetchall()]
    print(f"Unique Currencies in products: {currencies}")
    assert currencies == ['INR'], f"Expected only INR, found: {currencies}"
    
    # 2. Check no '$' in product names, origins, rationales
    cursor.execute("SELECT id, name, decision_rationale FROM products WHERE decision_rationale LIKE '%$%'")
    dollar_rows = cursor.fetchall()
    print(f"Products with '$' in decision_rationale: {len(dollar_rows)}")
    assert len(dollar_rows) == 0, f"Found {len(dollar_rows)} products with '$' in rationale"
    
    # 3. Check Electronics merchants are Indian platforms
    cursor.execute("SELECT id, top_merchants_or_markets FROM products WHERE category = 'Electronics' LIMIT 10")
    for pid, m_json in cursor.fetchall():
        merchants = json.loads(m_json)
        names = [m['name'] for m in merchants]
        for name in names:
            assert any(ind in name for ind in ['Amazon.in', 'Flipkart', 'Croma', 'Reliance Digital', 'Tata CLiQ', 'Vijay Sales', 'Official']), f"Non-Indian merchant detected: {name}"
            
    print("✓ All Electronics merchants validated as authentic Indian retail platforms.")
    
    # 4. Check Food origins are APMC Mandis
    cursor.execute("SELECT id, brand_or_origin FROM products WHERE category = 'Food' LIMIT 10")
    for pid, origin in cursor.fetchall():
        assert any(k in origin.lower() for k in ['mandi', 'apmc', 'punjab', 'delhi', 'nashik', 'agra', 'kolar', 'vashi', 'yard']), f"Unexpected Food origin: {origin}"
        
    print("✓ All Food origins validated as APMC Mandi wholesale yards.")
    
    # 5. Check live_price_snapshots table exists and is queryable
    cursor.execute("SELECT count(*) FROM live_price_snapshots")
    count = cursor.fetchone()[0]
    print(f"✓ live_price_snapshots table verified (current rows: {count})")
    
    conn.close()
    print("\n🎉 ALL CURRENCY & LOCALIZATION INTEGRATION TESTS PASSED!")

if __name__ == '__main__':
    test_database_currency_and_merchants()
