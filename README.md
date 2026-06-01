# SegmentIQ — Customer Segmentation Dashboard

A full-stack customer intelligence platform using **K-Means clustering**, **PCA**, and **scikit-learn**
with a stunning dark-mode dashboard frontend.

---

## 📁 Project Structure

```
customer_segmentation/
├── app.py                  ← Flask API (ML backend)
├── requirements.txt        ← Python dependencies
├── standalone.html         ← Open directly in browser (no backend needed)
└── templates/
    └── index.html          ← Dashboard (served by Flask)
```

---

## 🚀 OPTION A — Standalone (No Python needed)

Just open `standalone.html` in any browser — no installation required.
Uses built-in synthetic data and a browser-side rule-based classifier.

---

## 🐍 OPTION B — Full Stack with Python Backend (Recommended)

### Step 1 — Install Python
Make sure Python 3.8+ is installed:
```bash
python --version
# Should show: Python 3.x.x
```
Download from https://www.python.org/downloads/ if needed.

---

### Step 2 — Create a Virtual Environment (recommended)
```bash
# Navigate to project folder
cd customer_segmentation

# Create virtual environment
python -m venv venv

# Activate it:
# macOS / Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

---

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```
This installs:
- `flask` — web server
- `flask-cors` — cross-origin requests
- `numpy` — numerical computing
- `pandas` — data manipulation
- `scikit-learn` — K-Means, PCA, StandardScaler

---

### Step 4 — Run the Backend
```bash
python app.py
```
You should see:
```
✅  Customer Segmentation API running at http://127.0.0.1:5000
```

---

### Step 5 — Open the Dashboard

**Option 1 — Via Flask (recommended):**
Open your browser and go to:
```
http://127.0.0.1:5000
```

**Option 2 — Open standalone.html directly:**
Double-click `standalone.html` — this works even without the backend running.
Note: The "Predict Segment" button will use the rule-based fallback instead of real ML.

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serve the dashboard |
| `/api/overview` | GET | Segment counts, averages, percentages |
| `/api/scatter` | GET | PCA 2D coordinates for scatter plot |
| `/api/features` | GET | Mean feature values per segment |
| `/api/spend_distribution` | GET | Spend histogram per segment |
| `/api/predict` | POST | Predict segment for a new customer |

### Example: Predict a customer segment
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 28,
    "annual_income": 45000,
    "total_spend": 300,
    "purchase_frequency": 4,
    "days_since_last_purchase": 20,
    "loyalty_score": 6.0,
    "avg_order_value": 75
  }'
```

---

## 🧠 How It Works

1. **Data Generation** — 500 synthetic customers created across 5 realistic profiles
2. **Preprocessing** — All features normalized using `StandardScaler`
3. **Clustering** — `KMeans(n_clusters=5)` applied to 7 behavioral/demographic features
4. **Dimensionality Reduction** — `PCA(n_components=2)` for the scatter visualization
5. **API** — Flask serves data as JSON to the frontend
6. **Visualization** — Chart.js renders scatter, radar, bar, and pie charts

---

## ✏️ Customizing

### Use your own data
Replace the `generate_customer_data()` function in `app.py` with:
```python
import pandas as pd
df_raw = pd.read_csv("your_customers.csv")
```
Make sure your CSV has columns:
`age, annual_income, total_spend, purchase_frequency, days_since_last_purchase, loyalty_score, avg_order_value`

### Change the number of clusters
```python
df, km_model, scaler, feature_cols = run_clustering(df_raw, n_clusters=4)
```

---

## 🐛 Troubleshooting

**"ModuleNotFoundError"**
→ Run `pip install -r requirements.txt` again with your venv active.

**"Address already in use"**
→ Another process is on port 5000. Change the port:
```python
app.run(debug=True, port=5001)
```
Then visit `http://127.0.0.1:5001`

**Charts not loading / CORS error**
→ Make sure Flask is running on port 5000, or open via `http://127.0.0.1:5000` (not by file path).

**Windows: `venv\Scripts\activate` not working**
→ Run in PowerShell as Admin: `Set-ExecutionPolicy RemoteSigned`
