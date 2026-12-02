"""
Build the charts in README.md from the data and model in this repository.

Reads docs/dashboard_data.js (written by docs/build_dashboard_data.py) and
retrains the models with src/train_model.py to rank the held-out test set.
Run from the repository root:

    python docs/build_readme_charts.py

Writes light and dark SVGs to docs/images/charts/ and the region map to
docs/images/charts/churn-by-region.geojson.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "docs"))

import train_model  # noqa: E402
from svgcharts import diverging_bars, gains_chart, paired_bars, roc_chart, write_pair  # noqa: E402

OUT = ROOT / "docs" / "images" / "charts"
raw = (ROOT / "docs" / "dashboard_data.js").read_text()
data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
ov = data["overview"]
source = "Source: data/customers.csv (synthetic) and src/train_model.py"

# ROC curves for the three models on the held-out test set.
models = [{
    "name": m["name"], "selected": m["selected"], "roc": m["roc"],
    "auc_text": f"ROC-AUC {m['roc_auc']:.3f} test, {m['cv_mean']:.3f} cross-validated",
} for m in data["models"]]
write_pair(OUT, "roc-curves", roc_chart,
           "ROC curves on the held-out test set",
           f"{ov['test_n']} customers, {ov['test_churners']} of whom churned",
           source, models,
           "ROC curves for logistic regression, random forest and gradient boosting on the test set")

# Cumulative gains for the deployed model.
X, y, _ = train_model.load_and_preprocess(str(ROOT / "data" / "customers.csv"))
results, X_test, y_test = train_model.train_models(X, y)
best = results[ov["selected_model"]]
probs = best["model"].predict_proba(X_test)[:, 1]
ranked = np.asarray(y_test)[np.argsort(-probs, kind="mergesort")]
n, pos = len(ranked), ranked.sum()
curve = [[p, round(float(ranked[:int(round(n * p / 100))].sum() / pos * 100), 1)] for p in range(101)]
assert curve[20][1] == ov["top20_capture"], (curve[20], ov["top20_capture"])
write_pair(OUT, "gains-curve", gains_chart,
           "How many churners the model finds if you contact the riskiest first",
           f"{ov['selected_model']} (deployed), held-out test set of {n} customers",
           source, curve, [(20, curve[20][1])],
           f"Cumulative gains: the top 20% of customers by predicted risk include {curve[20][1]}% of churners",
           "churners")

# Churn rate inside and outside each segment.
seg_names = ["Aged 18 to 25", "2 or more complaints", "Digital engagement below 0.2",
             "Pricing satisfaction below 5", "Tenure of 6 months or less",
             "Not a loyalty member", "NPS below -20"]
rows = [(name, s["rate_in"], s["rate_out"]) for name, s in zip(seg_names, data["segments"])]
write_pair(OUT, "segments", paired_bars,
           "Churn rate inside and outside each segment",
           "Share of customers who churned, all 2,500 customers",
           "Source: data/customers.csv (synthetic). Associations only, not effects of any action.",
           rows, ov["churn_rate"], f"all customers {ov['churn_rate']}%",
           ("Customers in the segment", "Everyone else"),
           "Paired bars of churn rate inside and outside seven customer segments", 35)

# Standardised coefficients of the deployed logistic regression.
names = {
    "tenure_months": "Tenure (months)", "is_young": "Aged 18 to 25",
    "digital_engagement_score": "Digital engagement", "complaints_last_6m": "Complaints, last 6 months",
    "loyalty_member": "Loyalty member", "satisfaction_avg": "Average satisfaction",
    "pricing_satisfaction": "Pricing satisfaction", "service_satisfaction": "Service satisfaction",
    "nps_score": "NPS score", "age": "Age",
}
rows = [(names.get(c["feature"], c["feature"]), c["value"]) for c in data["coefficients"]]
write_pair(OUT, "coefficients", diverging_bars,
           "What moves the churn score",
           "Ten largest standardised coefficients of the deployed logistic regression",
           "Source: src/artifacts/model.pkl. Associations in synthetic data, not effects of any action.",
           rows, ("Lower churn risk", "Higher churn risk"),
           "Diverging bar chart of the ten largest logistic regression coefficients", 1.0)

# Region map. Region is drawn at random in data/generate_data.py and does not
# affect churn, so the differences between regions are noise.
centres = {
    "South East": (-0.75, 51.30), "North West": (-2.65, 53.85), "London": (-0.13, 51.51),
    "Wales": (-3.70, 52.35), "South West": (-3.50, 50.90), "Midlands": (-1.70, 52.70),
    "East Anglia": (1.00, 52.50), "Scotland": (-4.20, 56.60), "North East": (-1.75, 54.95),
}
features = []
for r in data["regions"]:
    features.append({
        "type": "Feature",
        "properties": {"region": r["label"], "customers": r["n"], "churn_rate": f"{r['rate']}%",
                       "marker-color": "#257de0", "marker-size": "medium"},
        "geometry": {"type": "Point", "coordinates": list(centres[r["label"]])},
    })
geo = {"type": "FeatureCollection", "features": features}
(OUT / "churn-by-region.geojson").write_text(json.dumps(geo, indent=1) + "\n")
print("charts written to", OUT.relative_to(ROOT))
