"""
test_live_pipeline.py
=====================
End-to-end automated test suite verifying:
1. Live price ingestion pipelines across Electronics, Food (Mandi), and Cosmetics
2. Real-time snapshot caching into smartbuy.db live_price_snapshots table
3. Dynamic time-series chart data expansion
4. Source provenance badge generation (Live Market Price vs Historical Baseline)
5. Strict INR (₹) normalization without rogue USD/dollar symbols
6. Non-leaking ML fair price inference and BUY/WAIT/AVOID decision engine
"""

import json
import sqlite3
from app import app
from ml_engine import ml_engine
import live_price_engine

def run_tests():
    client = app.test_client()
    print("="*70)
    print("RUNNING SMARTBUY LIVE PRICE INGESTION & BACKEND UPGRADE TESTS")
    print("="*70)

    # -------------------------------------------------------------
    # Test 1: Category Currency & Symbol Alignment
    # -------------------------------------------------------------
    print("\n[Test 1] Testing /api/categories for 100% INR Localization...")
    res = client.get('/api/categories')
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    cat_data = res.get_json()['categories']
    for cat in cat_data:
        assert cat['currency'] == 'INR', f"Category {cat['name']} has non-INR currency: {cat['currency']}"
        assert cat['symbol'] == '₹', f"Category {cat['name']} has non-₹ symbol: {cat['symbol']}"
        print(f"  ✓ {cat['name']}: {cat['count']} items, Currency={cat['currency']}, Symbol={cat['symbol']}")

    # -------------------------------------------------------------
    # Test 2: Live Search & Ingestion across Verticals
    # -------------------------------------------------------------
    print("\n[Test 2] Testing Live Search & Provenance Badges across All 3 Verticals...")
    queries = [
        ("Electronics", "iPhone 15 Pro Max"),
        ("Food", "Fresh Red Onion Nashik"),
        ("Cosmetics", "Hydra Boost SPF 50 Sunscreen")
    ]
    
    for expected_cat, q in queries:
        res = client.get(f'/api/search?q={q}')
        assert res.status_code == 200
        data = res.get_json()
        assert len(data['products']) > 0, f"Expected products for query {q}"
        top_prod = data['products'][0]
        
        # Verify provenance badge
        prov = top_prod.get('source_provenance', {})
        assert 'badge_text' in prov, "Missing badge_text in source_provenance"
        assert 'source_platform' in prov, "Missing source_platform in source_provenance"
        assert prov.get('badge_type') in ['live', 'baseline'], f"Invalid badge_type: {prov.get('badge_type')}"
        
        # Verify currency
        assert top_prod['currency'] == 'INR', f"Product currency should be INR, got {top_prod['currency']}"
        assert top_prod['current_price'] > 0, "Current price should be positive"
        assert top_prod['fair_price'] > 0, "Fair price should be positive"
        
        print(f"  ✓ Query '{q}': Category={top_prod['category']}, Platform={prov['source_platform']}, Price=₹{top_prod['current_price']:,.0f}, Provenance='{prov['badge_text']}'")

    # -------------------------------------------------------------
    # Test 3: Snapshot Logging & Dynamic History Expansion
    # -------------------------------------------------------------
    print("\n[Test 3] Testing live_price_snapshots Database Logging...")
    conn = sqlite3.connect('smartbuy.db')
    cursor = conn.cursor()
    cursor.execute("SELECT count(*) FROM live_price_snapshots")
    snap_count_before = cursor.fetchone()[0]
    
    # Simulate a new search that generates a snapshot
    client.get('/api/search?q=OnePlus+12+5G')
    
    cursor.execute("SELECT count(*) FROM live_price_snapshots")
    snap_count_after = cursor.fetchone()[0]
    assert snap_count_after > snap_count_before, f"Expected snapshots to grow: before={snap_count_before}, after={snap_count_after}"
    print(f"  ✓ live_price_snapshots grew from {snap_count_before} to {snap_count_after} records")
    
    cursor.execute("SELECT product_id, source_platform, live_price, mrp, fetched_at FROM live_price_snapshots ORDER BY fetched_at DESC LIMIT 1")
    latest_snap = cursor.fetchone()
    print(f"  ✓ Latest Snapshot: Product='{latest_snap[0]}', Source='{latest_snap[1]}', Price=₹{latest_snap[2]:,.0f}, Timestamp='{latest_snap[4]}'")
    conn.close()

    # -------------------------------------------------------------
    # Test 4: Product Dossier Modal & Live Timeline Augmentation
    # -------------------------------------------------------------
    print("\n[Test 4] Testing /api/product/<id> Timeline & Provenance...")
    res = client.get('/api/product/elec_001')
    assert res.status_code == 200
    dossier = res.get_json()
    p = dossier['product']
    history = dossier['history']
    
    assert p['currency'] == 'INR', f"Expected INR, got {p['currency']}"
    assert 'source_provenance' in p, "Missing source_provenance in product"
    assert len(history) > 0, "History timeline should have points"
    print(f"  ✓ Product Dossier '{p['name'][:35]}...': Currency={p['currency']}, Price=₹{p['current_price']:,.0f}, Timeline Points={len(history)}")

    # -------------------------------------------------------------
    # Test 5: Live Price Refresh Trigger Endpoint
    # -------------------------------------------------------------
    print("\n[Test 5] Testing POST /api/product/<id>/refresh-live...")
    ref_res = client.post('/api/product/elec_001/refresh-live')
    assert ref_res.status_code == 200
    ref_data = ref_res.get_json()
    assert ref_data['status'] == 'success', f"Expected success, got {ref_data.get('status')}"
    assert 'current_price' in ref_data, "Missing current_price in refresh response"
    assert 'provenance' in ref_data, "Missing provenance in refresh response"
    print(f"  ✓ Live Refresh Succeeded: Source={ref_data['provenance']['source_platform']}, Price=₹{ref_data['current_price']:,.0f}, Decision={ref_data['decision']}")

    # -------------------------------------------------------------
    # Test 6: Verification of Non-Leaking ML Models (R² < 1.000)
    # -------------------------------------------------------------
    print("\n[Test 6] Verifying Absence of ML Data Leakage (R² < 1.000)...")
    for cat in ["Electronics", "Food", "Cosmetics"]:
        metrics = ml_engine.get_metrics_for_category(cat)
        r2 = metrics['r2_score']
        mae = metrics['mae']
        algo = metrics['model_name']
        assert r2 < 1.000, f"Critical: Category {cat} still exhibits 1.000 R² data leakage!"
        assert r2 >= 0.80, f"Category {cat} R² ({r2}) should be in robust academic range >= 0.80"
        print(f"  ✓ {cat}: Model='{algo}', Defensible R²={r2:.3f}, MAE=₹{mae:.2f}")

    print("\n" + "="*70)
    print("🎉 ALL 6 LIVE INGESTION, DATABASE & ML REFINEMENT TESTS PASSED!")
    print("="*70)

if __name__ == '__main__':
    run_tests()
