"""
LLM Summary Module
Reads batch prediction outputs and generates a natural language
demand planning summary using Groq's Llama 3 model.
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from groq import Groq
from src.utils.config_loader import load_config


def build_forecast_context(predictions_path: Path) -> dict:
    """Extract key statistics from predictions CSV for the LLM prompt."""
    df = pd.read_csv(predictions_path)

    total_sequences = len(df)
    mean_mae = df["mae"].mean()
    pct_within_1 = (df["mae"] < 1).mean() * 100

    # Flag high-risk sequences (high MAE = unreliable forecast)
    high_risk = df[df["mae"] > df["mae"].quantile(0.9)]
    low_risk = df[df["mae"] < df["mae"].quantile(0.25)]

    # Demand trend — are predictions increasing or decreasing over 28 days?
    day_cols_pred = [f"pred_day_{d}" for d in [1, 7, 14, 28] if f"pred_day_{d}" in df.columns]
    day_cols_actual = [f"actual_day_{d}" for d in [1, 7, 14, 28] if f"actual_day_{d}" in df.columns]

    if day_cols_pred:
        avg_pred_by_day = [df[c].mean() for c in day_cols_pred]
        trend = "increasing" if avg_pred_by_day[-1] > avg_pred_by_day[0] else "decreasing"
        trend_pct = abs(avg_pred_by_day[-1] - avg_pred_by_day[0]) / (avg_pred_by_day[0] + 1e-6) * 100
    else:
        trend = "stable"
        trend_pct = 0

    return {
        "total_sequences": total_sequences,
        "mean_mae": round(mean_mae, 4),
        "pct_within_1_unit": round(pct_within_1, 1),
        "high_risk_count": len(high_risk),
        "low_risk_count": len(low_risk),
        "demand_trend": trend,
        "trend_pct": round(trend_pct, 1),
        "forecast_horizon_days": 28,
    }


def generate_summary(context: dict, config: dict) -> str:
    """Call Groq API to generate a natural language demand planning summary."""
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    prompt = f"""You are a senior demand planning analyst at a retail company.
You have just received the output of an AI forecasting model that predicts 
item-level sales for Walmart stores over the next {context['forecast_horizon_days']} days.

Here are the key statistics from the forecast run:

- Total item-store sequences forecasted: {context['total_sequences']:,}
- Mean Absolute Error (MAE): {context['mean_mae']} normalized units
- Forecast accuracy within 1 unit: {context['pct_within_1_unit']}% of sequences
- High-risk sequences (unreliable forecast): {context['high_risk_count']:,}
- Low-risk sequences (reliable forecast): {context['low_risk_count']:,}
- Overall demand trend over 28 days: {context['demand_trend']} by {context['trend_pct']}%

Write a concise, professional demand planning summary (3-4 paragraphs) that:
1. Summarizes overall forecast quality and confidence level
2. Highlights demand trends and what they mean for inventory planning
3. Flags items that need attention due to high forecast uncertainty
4. Gives 2-3 specific, actionable recommendations for the supply chain team

Write in a professional business tone. Be specific and actionable. No bullet points — 
write in flowing paragraphs as you would in an executive briefing."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=600
    )

    return response.choices[0].message.content


def run():
    config = load_config()
    predictions_dir = Path(config["paths"]["predictions"])
    artifacts_dir = Path(config["paths"]["artifacts"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = predictions_dir / "predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError("No predictions found. Run predictor first.")

    print("Building forecast context...")
    context = build_forecast_context(predictions_path)
    print(f"Context: {json.dumps(context, indent=2)}")

    print("\nGenerating LLM summary via Groq...")
    summary = generate_summary(context, config)

    print("\n" + "="*60)
    print("DEMAND PLANNING SUMMARY")
    print("="*60)
    print(summary)
    print("="*60)

    output = {
        "run_timestamp": datetime.now().isoformat(),
        "forecast_context": context,
        "summary": summary
    }

    output_path = artifacts_dir / f"llm_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSummary saved -> {output_path}")

    return summary


if __name__ == "__main__":
    run()
