"""
Customer Segmentation App - Flask Backend
Run: python app.py
"""

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import json

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC CUSTOMER DATA
# ─────────────────────────────────────────────
def generate_customer_data(n=500, seed=42):
    np.random.seed(seed)

    segments = {
        "High-Value Loyalists": dict(n=80,  age=(35,50), income=(80,150), spend=(800,2000), freq=(10,20), recency=(1,15)),
        "Young Explorers":      dict(n=120, age=(18,30), income=(20,50),  spend=(100,400),  freq=(3,8),   recency=(5,30)),
        "Budget Shoppers":      dict(n=150, age=(28,55), income=(25,45),  spend=(50,200),   freq=(2,6),   recency=(10,60)),
        "Occasional Buyers":    dict(n=100, age=(40,65), income=(50,90),  spend=(200,600),  freq=(1,4),   recency=(30,90)),
        "At-Risk Customers":    dict(n=50,  age=(30,60), income=(40,80),  spend=(300,700),  freq=(1,3),   recency=(60,180)),
    }

    rows = []
    labels = []
    for seg_name, p in segments.items():
        nn = p["n"]
        rows.append(pd.DataFrame({
            "customer_id": range(len(rows)*1000, len(rows)*1000 + nn),
            "age":         np.random.randint(*p["age"],    nn),
            "annual_income": np.random.randint(*p["income"], nn) * 1000,
            "total_spend": np.random.randint(*p["spend"],  nn),
            "purchase_frequency": np.random.randint(*p["freq"], nn),
            "days_since_last_purchase": np.random.randint(*p["recency"], nn),
            "loyalty_score": np.random.uniform(0, 10, nn).round(1),
            "avg_order_value": np.random.randint(50, 500, nn),
            "returns_count": np.random.randint(0, 5, nn),
            "email_open_rate": np.random.uniform(0, 1, nn).round(2),
        }))
        labels.extend([seg_name] * nn)

    df = pd.concat(rows, ignore_index=True)
    df["true_segment"] = labels
    return df


# ─────────────────────────────────────────────
# 2. CLUSTERING PIPELINE
# ─────────────────────────────────────────────
def run_clustering(df, n_clusters=5):
    features = ["age", "annual_income", "total_spend",
                "purchase_frequency", "days_since_last_purchase",
                "loyalty_score", "avg_order_value"]

    X = df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KMeans clustering
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(X_scaled)

    # PCA for 2D visualization
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    df["pca_x"] = coords[:, 0].round(3)
    df["pca_y"] = coords[:, 1].round(3)

    return df, km, scaler, features


# ─────────────────────────────────────────────
# 3. SEGMENT NAMING HEURISTIC
# ─────────────────────────────────────────────
SEGMENT_META = {
    0: {"name": "High-Value Loyalists", "color": "#6EE7B7", "icon": "👑"},
    1: {"name": "Young Explorers",      "color": "#93C5FD", "icon": "🚀"},
    2: {"name": "Budget Shoppers",      "color": "#FCD34D", "icon": "🛒"},
    3: {"name": "Occasional Buyers",    "color": "#F9A8D4", "icon": "🛍️"},
    4: {"name": "At-Risk Customers",    "color": "#FCA5A5", "icon": "⚠️"},
}


# ─────────────────────────────────────────────
# 4. PRECOMPUTE EVERYTHING AT STARTUP
# ─────────────────────────────────────────────
df_raw = generate_customer_data()
df, km_model, scaler, feature_cols = run_clustering(df_raw)


# ─────────────────────────────────────────────
# 5. API ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/overview")
def api_overview():
    total = len(df)
    segments = []
    for cid, meta in SEGMENT_META.items():
        sub = df[df["cluster"] == cid]
        segments.append({
            "id": cid,
            "name": meta["name"],
            "color": meta["color"],
            "icon": meta["icon"],
            "count": len(sub),
            "pct": round(len(sub) / total * 100, 1),
            "avg_spend": int(sub["total_spend"].mean()),
            "avg_income": int(sub["annual_income"].mean()),
            "avg_age": int(sub["age"].mean()),
            "avg_frequency": round(sub["purchase_frequency"].mean(), 1),
            "avg_recency": int(sub["days_since_last_purchase"].mean()),
            "avg_loyalty": round(sub["loyalty_score"].mean(), 1),
        })
    return jsonify({"total_customers": total, "segments": segments})


@app.route("/api/scatter")
def api_scatter():
    sample = df.sample(min(400, len(df)), random_state=1)
    points = []
    for _, r in sample.iterrows():
        meta = SEGMENT_META[int(r["cluster"])]
        points.append({
            "x": r["pca_x"], "y": r["pca_y"],
            "cluster": int(r["cluster"]),
            "color": meta["color"],
            "name": meta["name"],
            "spend": int(r["total_spend"]),
            "age": int(r["age"]),
        })
    return jsonify(points)


@app.route("/api/features")
def api_features():
    result = {}
    for cid, meta in SEGMENT_META.items():
        sub = df[df["cluster"] == cid]
        result[str(cid)] = {
            "name": meta["name"],
            "color": meta["color"],
            "means": {f: round(sub[f].mean(), 2) for f in feature_cols},
        }
    return jsonify(result)


@app.route("/api/spend_distribution")
def api_spend():
    bins = [0, 200, 400, 600, 800, 1000, 1500, 2000]
    labels = ["0-200", "200-400", "400-600", "600-800", "800-1k", "1k-1.5k", "1.5k+"]
    result = {}
    for cid, meta in SEGMENT_META.items():
        sub = df[df["cluster"] == cid]
        counts, _ = np.histogram(sub["total_spend"], bins=bins)
        result[str(cid)] = {"name": meta["name"], "color": meta["color"],
                             "distribution": counts.tolist(), "labels": labels}
    return jsonify(result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.json
    vals = [body.get(f, 0) for f in feature_cols]
    scaled = scaler.transform([vals])
    cid = int(km_model.predict(scaled)[0])
    meta = SEGMENT_META[cid]
    sub = df[df["cluster"] == cid]
    return jsonify({
        "cluster": cid,
        "name": meta["name"],
        "color": meta["color"],
        "icon": meta["icon"],
        "segment_size": len(sub),
        "avg_spend": int(sub["total_spend"].mean()),
    })


if __name__ == "__main__":
    print("\n✅  Customer Segmentation API running at http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
