import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from src.utils.config_loader import load_config

def run():
    config = load_config()
    predictions_dir = Path(config["paths"]["predictions"])
    features_dir = Path(config["paths"]["features_data"])
    output_dir = Path("dashboard/data")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading predictions...")
    preds = pd.read_csv(predictions_dir / "predictions.csv")

    X_val = np.load(features_dir / "X_val.npy")
    y_val = np.load(features_dir / "y_val.npy")

    from src.inference.predictor import get_latest_model
    model = get_latest_model(Path(config["paths"]["models"]))
    y_pred = model.predict(X_val, batch_size=1024, verbose=0)

    # Pick consistent demand item
    means = y_val.mean(axis=1)
    stds = y_val.std(axis=1)
    cv = stds / (means + 1e-6)
    good = (means > 0.5) & (means < 3) & (cv < 1.5)
    candidates = np.where(good)[0]
    best_idx = int(candidates[0]) if len(candidates) > 0 else 600
    print(f"Using sequence {best_idx} for display chart")

    print("Generating forecast chart...")
    fig = plt.figure(figsize=(16, 10), facecolor="#0f0f0f")
    fig.suptitle("Retail Demand Forecasting — M5 Walmart Pipeline",
                 color="white", fontsize=16, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.3)

    # Plot 1: Forecast vs Actual for consistent item
    ax1 = fig.add_subplot(gs[0, :])
    days = range(1, 29)
    actual = y_val[best_idx]
    predicted = y_pred[best_idx]

    ax1.plot(days, actual, color="#00d4ff", linewidth=2,
             marker="o", markersize=4, label="Actual")
    ax1.plot(days, predicted, color="#ff6b35", linewidth=2,
             linestyle="--", marker="s", markersize=4, label="Predicted")
    ax1.fill_between(days, predicted * 0.8, predicted * 1.2,
                     alpha=0.15, color="#ff6b35", label="±20% band")
    ax1.set_facecolor("#1a1a1a")
    ax1.set_title(f"28-Day Forecast vs Actual (consistent demand item, seq {best_idx})",
                  color="white", fontsize=13)
    ax1.set_xlabel("Forecast Day", color="#aaaaaa")
    ax1.set_ylabel("Normalized Units Sold", color="#aaaaaa")
    ax1.tick_params(colors="#aaaaaa")
    ax1.legend(facecolor="#2a2a2a", labelcolor="white")
    ax1.spines[:].set_color("#333333")
    ax1.grid(True, alpha=0.2, color="#444444")

    # Plot 2: MAE distribution
    ax2 = fig.add_subplot(gs[1, 0])
    mae_vals = preds["mae"].clip(0, 2)
    ax2.hist(mae_vals, bins=40, color="#00d4ff", alpha=0.8, edgecolor="#0f0f0f")
    ax2.axvline(mae_vals.mean(), color="#ff6b35", linewidth=2,
                label=f"Mean MAE: {mae_vals.mean():.2f}")
    ax2.set_facecolor("#1a1a1a")
    ax2.set_title("MAE Distribution", color="white", fontsize=12)
    ax2.set_xlabel("MAE", color="#aaaaaa")
    ax2.set_ylabel("Count", color="#aaaaaa")
    ax2.tick_params(colors="#aaaaaa")
    ax2.legend(facecolor="#2a2a2a", labelcolor="white")
    ax2.spines[:].set_color("#333333")
    ax2.grid(True, alpha=0.2, color="#444444")

    # Plot 3: Pred vs Actual on consistent items only
    ax3 = fig.add_subplot(gs[1, 1])
    consistent = (means > 0.3) & (cv < 2.0)
    ax3.scatter(y_val[consistent, 0], y_pred[consistent, 0],
                alpha=0.3, s=8, color="#00d4ff")
    max_val = min(5, max(y_val[consistent, 0].max(), y_pred[consistent, 0].max()))
    ax3.plot([0, max_val], [0, max_val], color="#ff6b35",
             linewidth=1.5, linestyle="--", label="Perfect forecast")
    ax3.set_facecolor("#1a1a1a")
    ax3.set_title("Predicted vs Actual — consistent demand items (Day 1)",
                  color="white", fontsize=12)
    ax3.set_xlabel("Actual Sales", color="#aaaaaa")
    ax3.set_ylabel("Predicted Sales", color="#aaaaaa")
    ax3.tick_params(colors="#aaaaaa")
    ax3.legend(facecolor="#2a2a2a", labelcolor="white")
    ax3.spines[:].set_color("#333333")
    ax3.grid(True, alpha=0.2, color="#444444")

    chart_path = output_dir / "forecast_dashboard.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"Chart saved -> {chart_path}")

    # Average forecast chart
    print("Generating average forecast chart...")
    consistent_idx = np.where(consistent)[0]
    sample = consistent_idx[:5000] if len(consistent_idx) > 5000 else consistent_idx
    avg_actual = y_val[sample].mean(axis=0)
    avg_pred = y_pred[sample].mean(axis=0)

    fig2, ax = plt.subplots(figsize=(14, 5), facecolor="#0f0f0f")
    days = range(1, 29)
    ax.plot(days, avg_actual, color="#00d4ff", linewidth=2, label="Actual (avg)")
    ax.plot(days, avg_pred, color="#ff6b35", linewidth=2,
            linestyle="--", label="Predicted (avg)")
    ax.fill_between(days, avg_pred * 0.85, avg_pred * 1.15,
                    alpha=0.15, color="#ff6b35", label="±15% band")
    ax.set_facecolor("#1a1a1a")
    ax.set_title("Average 28-Day Forecast vs Actual — consistent demand items",
                 color="white", fontsize=13)
    ax.set_xlabel("Forecast Day", color="#aaaaaa")
    ax.set_ylabel("Normalized Units Sold", color="#aaaaaa")
    ax.tick_params(colors="#aaaaaa")
    ax.legend(facecolor="#2a2a2a", labelcolor="white")
    ax.spines[:].set_color("#333333")
    ax.grid(True, alpha=0.2, color="#444444")
    plt.tight_layout()
    avg_path = output_dir / "avg_forecast.png"
    plt.savefig(avg_path, dpi=150, facecolor="#0f0f0f")
    plt.close()
    print(f"Avg chart saved -> {avg_path}")

    summary = {
        "total_sequences": len(preds),
        "mean_mae": round(float(preds["mae"].mean()), 4),
        "mean_rmse": round(float(preds["rmse"].mean()), 4),
        "pct_within_1_unit": round(float((preds["mae"] < 1).mean() * 100), 2),
        "pct_within_2_units": round(float((preds["mae"] < 2).mean() * 100), 2),
    }
    print("\nSummary stats:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    pd.DataFrame([summary]).to_csv(output_dir / "summary_stats.csv", index=False)
    print(f"\nAll outputs saved -> {output_dir}/")

if __name__ == "__main__":
    run()
