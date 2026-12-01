"""
AI Retention Insights
=====================
Turns a customer's churn risk profile into retention suggestions, either with
the Anthropic Claude API or, when no API key is set or the call fails, with a
rule-based fallback.

All statistics quoted in the suggestions come from src/artifacts/model_info.json,
which train_model.py computes from the synthetic training data. They describe
association in that data, not the effect of any retention action.
"""

import json
import os
from pathlib import Path

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
INFO_PATH = Path(__file__).parent / "artifacts" / "model_info.json"

SYSTEM_PROMPT = """You are a customer retention analyst at a UK car rental company.
Given a customer's profile, a model's churn probability and churn rates from the
company's (synthetic) customer data, write:
1. risk_summary: a plain-English risk summary of 2 or 3 sentences
2. recommendations: up to three specific retention actions, most important first,
   each with a one-sentence rationale

Only quote figures that appear in the input. Do not estimate the effect of an
action: the data shows which customers churn more, not what would change it.
Use UK English."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_summary": {"type": "string"},
        "recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["action", "rationale"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["risk_summary", "recommendations"],
    "additionalProperties": False,
}


def risk_level(prob: float) -> str:
    return "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.4 else "LOW"


def load_segments() -> dict:
    with open(INFO_PATH) as f:
        return json.load(f)["segments"]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _compare(seg: dict) -> str:
    return (f"In the training data, customers {seg['label_in']} churned at {_pct(seg['rate_in'])}, "
            f"against {_pct(seg['rate_out'])} for {seg['label_out']}.")


def generate_ai_insights(customer_profile: dict, churn_probability: float) -> dict:
    """
    Generate retention suggestions for one customer.

    Returns a dict with risk_summary, recommendations (list of {action,
    rationale}) and source ("claude" or "rules"). If the Claude call fails,
    the rule-based result is returned with an "error" message.
    """
    segments = load_segments()
    if HAS_ANTHROPIC and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return _call_claude(customer_profile, churn_probability, segments)
        except Exception as e:  # network, API or parsing problem: fall back to the rules
            result = _rule_based(customer_profile, churn_probability, segments)
            result["error"] = f"Claude call failed ({type(e).__name__}: {e}); showing rule-based suggestions."
            return result
    return _rule_based(customer_profile, churn_probability, segments)


def _call_claude(profile: dict, prob: float, segments: dict) -> dict:
    p = profile
    seg_lines = "\n".join(
        f"- {_compare(s)}" for k, s in segments.items() if isinstance(s, dict)
    )
    prompt = f"""Customer profile:
- Age: {p.get('age')}
- Tenure: {p.get('tenure_months')} months
- Monthly spend: £{p.get('monthly_spend_gbp', 0):.2f}
- Rentals (12 months): {p.get('num_rentals_12m')}
- Digital engagement score (0 to 1): {p.get('digital_engagement_score', 0):.3f}
- Pricing satisfaction: {p.get('pricing_satisfaction')}/10
- Service satisfaction: {p.get('service_satisfaction')}/10
- NPS score: {p.get('nps_score')}
- Loyalty member: {'Yes' if p.get('loyalty_member') else 'No'}
- Complaints (6 months): {p.get('complaints_last_6m')}
- Region: {p.get('region', 'Unknown')}

Predicted churn probability: {prob:.1%} ({risk_level(prob)} risk)
Overall churn rate in the data: {_pct(segments['overall_rate'])}

Churn rates by segment:
{seg_lines}"""

    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        # If the model's safety classifier declines, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the request was declined")
    text = next(b.text for b in response.content if b.type == "text")
    result = json.loads(text)
    result["recommendations"] = result["recommendations"][:3]
    result["source"] = "claude"
    return result


def _rule_based(profile: dict, prob: float, segments: dict) -> dict:
    """Deterministic suggestions when Claude is not available."""
    rules = [
        (profile.get("age", 30) < 26, "young", "young age",
         "Offer a young driver discount linked to loyalty tiers"),
        (profile.get("complaints_last_6m", 0) >= 2, "complaints", "repeat complaints",
         "Assign a named contact to resolve open complaints and offer a service recovery credit"),
        (profile.get("digital_engagement_score", 0.5) < 0.2, "low_engagement", "low digital engagement",
         "Send a personalised app onboarding sequence with a first-booking incentive"),
        (not profile.get("loyalty_member"), "non_loyal", "no loyalty membership",
         "Invite the customer to the loyalty programme with a joining bonus"),
        (profile.get("pricing_satisfaction", 5) < 5, "low_pricing_sat", "low pricing satisfaction",
         "Contact the customer with a pricing plan matched to how often they rent"),
        (profile.get("nps_score", 0) < -20, "detractor", "a detractor NPS score",
         "Start a detractor follow-up: a manager call to understand the problem"),
        (profile.get("tenure_months", 12) <= 6, "new_customer", "short tenure",
         "Add the customer to an early-life welcome and check-in programme"),
    ]
    hits = [(key, factor, action) for applies, key, factor, action in rules if applies]

    recommendations = [{"action": action, "rationale": _compare(segments[key])}
                       for key, _, action in hits[:3]]
    if not recommendations:
        recommendations.append({
            "action": "Keep in light-touch contact, such as a quarterly usage email",
            "rationale": "None of the higher-risk segments used by these rules applies to this customer.",
        })

    factors = [factor for _, factor, _ in hits]
    if factors:
        listed = factors[0] if len(factors) == 1 else ", ".join(factors[:-1]) + " and " + factors[-1]
        summary = (f"This customer has a {risk_level(prob)} churn risk ({prob:.0%} predicted probability, "
                   f"against {_pct(segments['overall_rate'])} overall). Risk factors present: {listed}.")
    else:
        summary = (f"This customer has a {risk_level(prob)} churn risk ({prob:.0%} predicted probability, "
                   f"against {_pct(segments['overall_rate'])} overall). None of the higher-risk segments "
                   "used by these rules applies.")

    return {"risk_summary": summary, "recommendations": recommendations, "source": "rules"}


if __name__ == "__main__":
    import pickle
    import sys

    import pandas as pd

    sys.path.insert(0, str(Path(__file__).parent))
    from features import engineer

    sample = {
        "age": 22, "gender": "Male", "tenure_months": 4, "monthly_spend_gbp": 85.50,
        "num_rentals_12m": 3, "digital_engagement_score": 0.12,
        "pricing_satisfaction": 4, "service_satisfaction": 6,
        "nps_score": -35, "loyalty_member": 0, "complaints_last_6m": 2,
        "region": "London",
    }
    with open(INFO_PATH.parent / "model.pkl", "rb") as f:
        model = pickle.load(f)
    prob = float(model.predict_proba(engineer(pd.DataFrame([sample])))[0][1])
    print(json.dumps(generate_ai_insights(sample, churn_probability=prob), indent=2, ensure_ascii=False))
