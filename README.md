# Customer Churn Predictor

> **[Interactive dashboard](https://megghasharma.github.io/churn-predictor-ai/)**: churn by segment, example predictions and model performance, all computed from the data in this repository.

Predicts which customers of a UK car rental company are likely to leave, explains what drives the score, and suggests retention actions, using scikit-learn and the Anthropic Claude API.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Claude API](https://img.shields.io/badge/Claude_API-D97757?style=flat-square&logo=anthropic&logoColor=white)
![Data](https://img.shields.io/badge/Data-synthetic-64748b?style=flat-square)
![Licence](https://img.shields.io/badge/Licence-MIT-2ea44f?style=flat-square)

<p align="center">
  <a href="https://megghasharma.github.io/churn-predictor-ai/"><img src="docs/images/dashboard-overview.png" alt="Dashboard overview: customers, churn rate, test ROC-AUC, churn rate by segment and the model's largest coefficients" width="900"></a>
  <br><sub>The overview tab of the <a href="https://megghasharma.github.io/churn-predictor-ai/">live dashboard</a>. Every figure comes from the data and code in this repository.</sub>
</p>

## Overview

- **Data:** 2,500 synthetic customers. The scenario follows my MSc consultancy project on customer retention for a car rental company, but every value is drawn at random by `data/generate_data.py` (fixed seed). No company data is used and nothing here describes a real business.
- **Models:** logistic regression, random forest and gradient boosting, compared with 5-fold cross-validation and a held-out test set.
- **Suggestions:** the Claude API turns a customer's profile, risk score and the dataset's segment churn rates into retention suggestions. Without an API key, simple rules do the same.
- **App:** a Streamlit app with a dashboard, single-customer scoring, retention suggestions and model comparison.

## How it works

```mermaid
flowchart LR
    A["Synthetic customers<br/>data/generate_data.py"] --> B["Feature engineering<br/>src/features.py"]
    B --> C["Three models compared<br/>5-fold CV and held-out test"]
    C --> D["Deployed model<br/>logistic regression"]
    D --> E["Churn risk score<br/>for one customer"]
    E --> F["Retention suggestions<br/>Claude API or rules"]
    E --> G["Streamlit app and<br/>static dashboard"]
```

## What the data shows

Overall churn is **17.2%** (429 of 2,500 customers).

| Segment | Churn rate | Everyone else |
|---------|-----------|---------------|
| Aged 18 to 25 | 29.8% | 11.7% |
| 2 or more complaints in 6 months | 30.8% | 13.8% |
| Digital engagement below 0.2 | 23.4% | 14.0% |
| Pricing satisfaction below 5 | 22.8% | 13.6% |
| 6 months or less of tenure | 22.6% | 14.5% |
| Not loyalty members | 21.8% | 14.2% |
| NPS below -20 | 19.5% | 15.7% |

In the logistic regression, the largest standardised coefficients are tenure (longer tenure, lower risk), being aged 18 to 25, digital engagement, and number of complaints. These are associations in synthetic data, not measured effects of any action.

## Model performance

<p align="center">
  <img src="docs/images/model-performance.png" alt="ROC curves for the three models, model comparison table and confusion matrix" width="900">
</p>

Test figures are on a held-out 20% of customers (500, of whom 86 churned). The deployed model is the one with the best cross-validated ROC-AUC on the training split.

| Model | Test ROC-AUC | Test PR-AUC | CV ROC-AUC | Churners in top 20% by risk |
|-------|-------------|-------------|------------|----------------------------|
| **Logistic Regression (deployed)** | **0.816** | **0.438** | **0.816 ± 0.017** | **55.8%** |
| Random Forest | 0.800 | 0.466 | 0.773 ± 0.011 | 55.8% |
| Gradient Boosting | 0.793 | 0.473 | 0.752 ± 0.031 | 48.8% |

At the default 0.5 threshold the logistic regression flags few customers (recall 20.9%), because churn is relatively rare. The model is more useful as a ranking: the 20% of test customers with the highest predicted risk include 55.8% of those who churned.

## What the model can and cannot tell a manager

The model ranks customers by churn risk. It does not say which action would keep a given customer. The segment churn rates describe who leaves, and the suggestions in the app are starting points to test (for example in a controlled trial), not predicted effects.

## Project structure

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
│   └── images/                 # Screenshots used in this README
├── requirements.txt
└── README.md
```

## Quick start

```bash
git clone https://github.com/megghasharma/churn-predictor-ai.git
cd churn-predictor-ai
pip install -r requirements.txt

# Optional: regenerate the data and retrain (the results above come from these files)
python data/generate_data.py
python src/train_model.py
python docs/build_dashboard_data.py

# Launch the app
streamlit run src/app.py
```

`src/artifacts/model.pkl` is a pickled scikit-learn pipeline saved with scikit-learn 1.9.1, the version pinned in `requirements.txt`. If you use another version, retrain first.

### Claude suggestions (optional)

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

## Tech stack

**Data and ML:** Python, pandas, NumPy, scikit-learn
**App and charts:** Streamlit, Plotly, Chart.js
**AI:** Anthropic Claude API

## Author

**Megha Sharma**, MSc Management (Business Analytics), Swansea University
- [Portfolio](https://megghasharma.github.io) · [LinkedIn](https://www.linkedin.com/in/megha-sharma-6a47861a9/)

## Licence

MIT. See [LICENSE](LICENSE).
