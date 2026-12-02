<p align="center">
  <img src="docs/images/banner.svg" alt="Customer Churn Predictor: scores churn risk, explains the score and suggests retention actions" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Claude_API-D97757?style=flat-square&logo=anthropic&logoColor=white" alt="Claude API">
  <img src="https://img.shields.io/badge/Data-synthetic-64748b?style=flat-square" alt="Synthetic data">
  <img src="https://img.shields.io/badge/Licence-MIT-2ea44f?style=flat-square" alt="MIT licence">
</p>

<p align="center">
  <a href="https://megghasharma.github.io/churn-predictor-ai/"><b>Open the interactive dashboard</b></a> ·
  <a href="#-what-the-data-shows">Charts</a> ·
  <a href="#churn-by-region">Map</a> ·
  <a href="#-model-performance">Model performance</a> ·
  <a href="#-quick-start">Quick start</a>
</p>

Predicts which customers of a UK car rental company are likely to leave, explains what drives the score, and suggests retention actions, using scikit-learn and the Anthropic Claude API.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cover-dark.svg">
  <img src="docs/images/cover-light.svg" alt="Illustration: customers of a car rental company, one walking away, feed a churn model; a dashboard dial shows churn risk and a suggested retention action." width="760">
</picture>
</p>

## <img src="docs/images/icons/play.svg" width="26" height="26" align="absmiddle" alt=""> Demo

<p align="center">
  <a href="https://megghasharma.github.io/churn-predictor-ai/"><img src="docs/images/demo.gif" alt="Recording of the dashboard: overview, churn by segment, three example customers scored by the model, and model performance" width="880"></a>
  <br><sub>A recording of the <a href="https://megghasharma.github.io/churn-predictor-ai/">live dashboard</a>. Every figure on it comes from the data and code in this repository.</sub>
</p>

## <img src="docs/images/icons/layers.svg" width="26" height="26" align="absmiddle" alt=""> Overview

- **Data:** 2,500 synthetic customers. The scenario follows my MSc consultancy project on customer retention for a car rental company, but every value is drawn at random by `data/generate_data.py` (fixed seed). No company data is used and nothing here describes a real business.
- **Models:** logistic regression, random forest and gradient boosting, compared with 5-fold cross-validation and a held-out test set.
- **Suggestions:** the Claude API turns a customer's profile, risk score and the dataset's segment churn rates into retention suggestions. Without an API key, simple rules do the same.
- **App:** a Streamlit app with a dashboard, single-customer scoring, retention suggestions and model comparison.

## <img src="docs/images/icons/workflow.svg" width="26" height="26" align="absmiddle" alt=""> How it works

```mermaid
flowchart LR
    A["Synthetic customers<br/>data/generate_data.py"] --> B["Feature engineering<br/>src/features.py"]
    B --> C["Three models compared<br/>5-fold CV and held-out test"]
    C --> D["Deployed model<br/>logistic regression"]
    D --> E["Churn risk score<br/>for one customer"]
    E --> F["Retention suggestions<br/>Claude API or rules"]
    E --> G["Streamlit app and<br/>static dashboard"]
```

## <img src="docs/images/icons/chart-column.svg" width="26" height="26" align="absmiddle" alt=""> What the data shows

Overall churn is **17.2%** (429 of 2,500 customers). Customers aged 18 to 25 and those with repeat complaints churn at nearly twice the rate of everyone else.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/segments-dark.svg">
  <img src="docs/images/charts/segments-light.svg" alt="Paired bar chart: churn rate inside and outside seven customer segments, against 17.2% overall" width="800">
</picture>
</p>

<details>
<summary>Show the figures as a table</summary>

| Segment | Churn rate | Everyone else |
|---------|-----------|---------------|
| Aged 18 to 25 | 29.8% | 11.7% |
| 2 or more complaints in 6 months | 30.8% | 13.8% |
| Digital engagement below 0.2 | 23.4% | 14.0% |
| Pricing satisfaction below 5 | 22.8% | 13.6% |
| 6 months or less of tenure | 22.6% | 14.5% |
| Not loyalty members | 21.8% | 14.2% |
| NPS below -20 | 19.5% | 15.7% |

</details>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/coefficients-dark.svg">
  <img src="docs/images/charts/coefficients-light.svg" alt="Diverging bar chart of the ten largest standardised coefficients of the logistic regression" width="800">
</picture>
</p>

In the logistic regression, the largest standardised coefficients are tenure (longer tenure, lower risk), being aged 18 to 25, digital engagement, and number of complaints. These are associations in synthetic data, not measured effects of any action.

### Churn by region

GitHub draws the block below as an interactive map: zoom in and click a marker to see the region's churn rate and number of customers.

```geojson
{
  "type": "FeatureCollection",
  "features": [
    {"type": "Feature", "properties": {"region": "South East", "customers": 348, "churn_rate": "19.3%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-0.75, 51.3]}},
    {"type": "Feature", "properties": {"region": "North West", "customers": 288, "churn_rate": "19.1%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-2.65, 53.85]}},
    {"type": "Feature", "properties": {"region": "London", "customers": 504, "churn_rate": "18.5%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-0.13, 51.51]}},
    {"type": "Feature", "properties": {"region": "Wales", "customers": 123, "churn_rate": "17.1%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-3.7, 52.35]}},
    {"type": "Feature", "properties": {"region": "South West", "customers": 279, "churn_rate": "16.5%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-3.5, 50.9]}},
    {"type": "Feature", "properties": {"region": "Midlands", "customers": 335, "churn_rate": "16.4%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-1.7, 52.7]}},
    {"type": "Feature", "properties": {"region": "East Anglia", "customers": 160, "churn_rate": "16.2%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [1.0, 52.5]}},
    {"type": "Feature", "properties": {"region": "Scotland", "customers": 241, "churn_rate": "14.5%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-4.2, 56.6]}},
    {"type": "Feature", "properties": {"region": "North East", "customers": 222, "churn_rate": "14.0%", "marker-color": "#257de0", "marker-size": "medium"}, "geometry": {"type": "Point", "coordinates": [-1.75, 54.95]}}
  ]
}
```

Region is drawn at random in `data/generate_data.py` and does not feed into churn, so the spread from 14.0% to 19.3% is noise. That is worth knowing before anyone acts on a regional chart. Marker positions are approximate centres of each region.

## <img src="docs/images/icons/gauge.svg" width="26" height="26" align="absmiddle" alt=""> Model performance

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/roc-curves-dark.svg">
  <img src="docs/images/charts/roc-curves-light.svg" alt="ROC curves for logistic regression, random forest and gradient boosting on the held-out test set" width="800">
</picture>
</p>

Test figures are on a held-out 20% of customers (500, of whom 86 churned). The deployed model is the one with the best cross-validated ROC-AUC on the training split.

| Model | Test ROC-AUC | Test PR-AUC | CV ROC-AUC | Churners in top 20% by risk |
|-------|-------------|-------------|------------|----------------------------|
| **Logistic Regression (deployed)** | **0.816** | **0.438** | **0.816 ± 0.017** | **55.8%** |
| Random Forest | 0.800 | 0.466 | 0.773 ± 0.011 | 55.8% |
| Gradient Boosting | 0.793 | 0.473 | 0.752 ± 0.031 | 48.8% |

At the default 0.5 threshold the logistic regression flags few customers (recall 20.9%), because churn is relatively rare. The model is more useful as a ranking: the 20% of test customers with the highest predicted risk include 55.8% of those who churned.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/gains-curve-dark.svg">
  <img src="docs/images/charts/gains-curve-light.svg" alt="Cumulative gains curve: the 20% of test customers with the highest predicted risk include 55.8% of churners" width="800">
</picture>
</p>

## <img src="docs/images/icons/scale.svg" width="26" height="26" align="absmiddle" alt=""> What the model can and cannot tell a manager

The model ranks customers by churn risk. It does not say which action would keep a given customer. The segment churn rates describe who leaves, and the suggestions in the app are starting points to test (for example in a controlled trial), not predicted effects.

## <img src="docs/images/icons/folder-tree.svg" width="26" height="26" align="absmiddle" alt=""> Project structure

```
├── data/
│   ├── generate_data.py        # Synthetic data generator (2,500 records)
│   └── customers.csv           # Generated dataset
├── src/
│   ├── features.py             # Feature engineering shared by training and the app
│   ├── train_model.py          # Training, evaluation and model selection
│   ├── ai_insights.py          # Claude API suggestions with a rule-based fallback
│   ├── app.py                  # Streamlit app (4 pages)
│   └── artifacts/              # Saved model, metrics, feature list, segment statistics
├── docs/
│   ├── index.html              # Static dashboard (GitHub Pages)
│   ├── build_dashboard_data.py # Computes every figure shown on the dashboard
│   ├── build_readme_charts.py  # Draws the charts and map in this README
│   ├── svgcharts.py            # Small SVG chart writer used by the script above
│   └── images/                 # Banner, demo recording, icons and charts
├── requirements.txt
└── README.md
```

## <img src="docs/images/icons/rocket.svg" width="26" height="26" align="absmiddle" alt=""> Quick start

```bash
git clone https://github.com/megghasharma/churn-predictor-ai.git
cd churn-predictor-ai
pip install -r requirements.txt

# Optional: regenerate the data and retrain (the results above come from these files)
python data/generate_data.py
python src/train_model.py
python docs/build_dashboard_data.py
python docs/build_readme_charts.py

# Launch the app
streamlit run src/app.py
```

`src/artifacts/model.pkl` is a pickled scikit-learn pipeline saved with scikit-learn 1.9.1, the version pinned in `requirements.txt`. If you use another version, retrain first.

### <img src="docs/images/icons/sparkles.svg" width="26" height="26" align="absmiddle" alt=""> Claude suggestions (optional)

```bash
export ANTHROPIC_API_KEY=your_key_here
```

The app uses `claude-opus-5-5` by default; set `CLAUDE_MODEL` to use another model. Responses are constrained to a JSON schema, and the prompt tells Claude to quote only figures given to it. Requests use the API's server-side fallback (beta): if the primary model's safety classifier declines a request, the API retries it on a fallback model. To turn this off, remove the `betas` and `fallbacks` arguments in `_call_claude` in `src/ai_insights.py`. If the call fails, the app shows the rule-based suggestions and says so.

Example rule-based output for a 22-year-old customer with two complaints and low engagement, scored by the deployed model (`python src/ai_insights.py`):

```json
{
  "risk_summary": "This customer has a HIGH churn risk (84% predicted probability, against 17.2% overall). Risk factors present: young age, repeat complaints, low digital engagement, no loyalty membership, low pricing satisfaction, a detractor NPS score and short tenure.",
  "recommendations": [
    {
      "action": "Offer a young driver discount linked to loyalty tiers",
      "rationale": "In the training data, customers aged 18 to 25 churned at 29.8%, against 11.7% for those aged 26 and over."
    }
  ],
  "source": "rules"
}
```

(Shortened: the full output has three suggestions.)

## <img src="docs/images/icons/boxes.svg" width="26" height="26" align="absmiddle" alt=""> Tech stack

**Data and ML:** Python, pandas, NumPy, scikit-learn
**App and charts:** Streamlit, Plotly, Chart.js
**AI:** Anthropic Claude API

## <img src="docs/images/icons/user.svg" width="26" height="26" align="absmiddle" alt=""> Author

**Megha Sharma**, MSc Management (Business Analytics), Swansea University
- [Portfolio](https://megghasharma.github.io) · [LinkedIn](https://www.linkedin.com/in/megha-sharma-6a47861a9/)

## <img src="docs/images/icons/scroll-text.svg" width="26" height="26" align="absmiddle" alt=""> Licence

MIT. See [LICENSE](LICENSE).
