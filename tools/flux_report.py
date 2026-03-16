import os
import shutil
import json
from typing import TypedDict, List, Optional
import pandas as pd
import numpy as np
from scipy.stats import linregress
from statsmodels.tsa.seasonal import STL
import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px

def safe_write_image(fig, path: str, **kwargs):
    try:
        pio.write_image(fig, path, **kwargs)
        return True
    except Exception as e:
        print(f"[WARNING] Image export failed for {path}: {e}")
        return False


def detect_value_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "unknown"
    if pd.api.types.is_numeric_dtype(non_null):
        return "numeric"
    return "categorical"

class FluxReportResult(TypedDict):
    report_path: str
    series_analyzed: int
    top_series: List[str]
    visualizations: List[str]
    summary_stats: dict

def load_and_prepare_data(csv_file: str):
    df_raw = pd.read_csv(csv_file)

    df_raw["_time"] = pd.to_datetime(df_raw["_time"], errors="coerce")

    # Preserve raw + numeric
    df_raw["_value_raw"] = df_raw["_value"]
    df_raw["_value_num"] = pd.to_numeric(df_raw["_value"], errors="coerce")

    system_cols = {
        "result", "table", "_start", "_stop",
        "_time", "_value", "_value_raw", "_value_num",
        "_field", "_measurement"
    }

    tag_cols = [
        col for col in df_raw.columns
        if col not in system_cols and df_raw[col].nunique(dropna=True) > 1
    ]

    if tag_cols:
        df_raw["series_id"] = df_raw[tag_cols].astype(str).agg("_".join, axis=1)
    else:
        df_raw["series_id"] = df_raw["_field"]

    # Pivot numeric values only
    df = df_raw.pivot_table(
        index="_time",
        columns="series_id",
        values="_value_num",
        aggfunc="mean"
    ).sort_index()

    # Human labels
    series_labels = {}
    for col in df.columns:
        subset = df_raw[df_raw["series_id"] == col]
        if tag_cols:
            series_labels[col] = "_".join(subset[tag_cols].mode().astype(str).iloc[0])
        else:
            series_labels[col] = subset["_field"].mode()[0]

    return df, series_labels, df_raw

def calculate_time_aware_trend(series: pd.Series) -> dict:
    if len(series) < 3:
        return {"slope": 0.0, "r2": 0.0, "p": 1.0}
    time_delta = (series.index - series.index[0]).total_seconds().astype(float)
    slope, _, r, p, _ = linregress(time_delta, series.values)
    return {"slope": slope * 86400, "r2": r**2, "p": p}


def calculate_growth(series: pd.Series) -> float:
    if len(series) < 2:
        return 0.0
    baseline = np.median(series[:max(3, len(series)//10)])
    return np.clip(
        (series.iloc[-1] - baseline) / (abs(baseline) + 1e-6) * 100,
        -500, 500
    )

def rolling_anomalies(series: pd.Series, window=12, z_thresh=3):
    if len(series) < window:
        return []
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    z = (series - mean) / (std + 1e-6)
    return series.index[np.abs(z) > z_thresh].tolist()


def detect_seasonality(series: pd.Series) -> bool:
    if len(series) < 24:
        return False
    try:
        stl = STL(series, period=max(7, len(series)//10))
        res = stl.fit()
        strength = np.var(res.seasonal) / (np.var(series) + 1e-6)
        return strength > 0.1
    except Exception:
        return False


def detect_recent_change(series: pd.Series, window=5) -> float:
    if len(series) < window * 2:
        return 0.0
    return (
        (series[-window:].mean() - series[:-window].mean())
        / (abs(series[:-window].mean()) + 1e-6)
    ) * 100


def analyze_series(series: pd.Series) -> Optional[dict]:
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(series) < 3:
        return None

    trend = calculate_time_aware_trend(series)
    mean = series.mean()
    std = series.std()

    return {
        "mean": mean,
        "std": std,
        "cv": std / (abs(mean) + 1e-6),
        "trend_slope_per_day": trend["slope"],
        "growth_pct": calculate_growth(series),
        "recent_change_pct": detect_recent_change(series),
        "anomaly_count": len(rolling_anomalies(series)),
        "seasonality": detect_seasonality(series),
    }


def calculate_importance(m: dict) -> float:
    score = (
        min(abs(m["growth_pct"]) / 100, 1) * 0.3 +
        min(abs(m["recent_change_pct"]) / 50, 1) * 0.25 +
        min(m["anomaly_count"] / 10, 1) * 0.2 +
        min(abs(m["trend_slope_per_day"]) / 0.01, 1) * 0.05 +
        min(m["cv"] / 2, 1) * 0.25
    )
    return round(score / 1.05 * 100, 2)


def classify_signal(score: float) -> str:
    return "Critical" if score >= 80 else "High" if score >= 60 else "Medium" if score >= 40 else "Low"


def generate_insights(m: dict) -> List[str]:
    insights = []
    if m["growth_pct"] > 10:
        insights.append("Strong upward growth detected.")
    if m["growth_pct"] < -10:
        insights.append("Significant decline detected.")
    if m["anomaly_count"] > 5:
        insights.append("Frequent anomalies present.")
    if m["seasonality"]:
        insights.append("Clear seasonal pattern detected.")
    if abs(m["recent_change_pct"]) > 15:
        insights.append("Recent behavior deviates strongly from baseline.")
    return insights

def create_visualizations(df, summary_df, df_raw, series_labels, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    IMG = dict(format="png", width=1200, height=700, scale=2)
    paths = []

    numeric_cols = df.columns[df.notna().any()].tolist()
    if numeric_cols:
        fig = go.Figure()
        for col in numeric_cols:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], mode="lines", name=series_labels[col]
            ))
        fig.update_layout(title="Time-Series Overview", xaxis_title="Time", yaxis_title="Value")
        html = os.path.join(output_dir, "all_series_plot.html")
        png = os.path.join(output_dir, "all_series_plot.png")
        fig.write_html(html, include_plotlyjs="cdn")
        safe_write_image(fig, png, **IMG)
        paths.append(html)

    if not summary_df.empty and len(summary_df) > 1:
        summary_df["SeriesLabel"] = summary_df["Series"].map(series_labels)

        scatter_fig = px.scatter(
            summary_df,
            x="Mean",
            y="CV",
            size="Importance",
            color="Severity",
            hover_name="SeriesLabel",
            title="Mean vs Volatility (Bubble = Importance)",
            labels={"Mean": "Average Value", "CV": "Coefficient of Variation"}
        )
        html = os.path.join(output_dir, "mean_vs_volatility.html")
        png = os.path.join(output_dir, "mean_vs_volatility.png")
        scatter_fig.write_html(html, include_plotlyjs="cdn")
        safe_write_image(scatter_fig, png, **IMG)
        paths.append(html)

        if "unit_serial" in df_raw.columns and df_raw["unit_serial"].nunique() > 1:
            # Map unit_serial to summary_df
            series_to_unit = (
                df_raw[["series_id", "unit_serial"]]
                .dropna()
                .drop_duplicates()
                .set_index("series_id")["unit_serial"]
                .to_dict()
            )

            summary_df["unit_serial"] = summary_df["Series"].map(series_to_unit)

            hist_fig = px.histogram(
                summary_df,
                x="Mean",
                color="unit_serial",
                nbins=10,
                barmode="stack",
                opacity=0.6,
                title="Distribution of Mean by Unit Serial"
            )

        else:
            # Fallback: original single histogram
            hist_fig = px.histogram(
                summary_df,
                x="Mean",
                nbins=10,
                title="Distribution of Mean"
            )

        hist_fig.update_layout(
            xaxis_title="Mean",
            yaxis_title="Count"
        )

        hist_html = os.path.join(output_dir, "importance_histogram.html")
        hist_png = os.path.join(output_dir, "importance_histogram.png")

        hist_fig.write_html(hist_html, include_plotlyjs="cdn")
        safe_write_image(hist_fig, hist_png, **IMG)
        paths.append(hist_html)

        pie_col = "_field"
        for c in ["unit_serial", "path", "offset"]:
            if c in df_raw.columns and df_raw[c].nunique() > 1:
                pie_col = c
                break

        pie_fig = px.pie(
            df_raw,
            names=pie_col,
            title=f"Time-Series {pie_col} Distribution"
        )
        html = os.path.join(output_dir, "importance_pie_chart.html")
        png = os.path.join(output_dir, "importance_pie_chart.png")
        pie_fig.write_html(html, include_plotlyjs="cdn")
        safe_write_image(pie_fig, png, **IMG)
        paths.append(html)

    for sid in df_raw["series_id"].unique():
        raw = df_raw[df_raw["series_id"] == sid]["_value_raw"]
        if detect_value_type(raw) != "categorical":
            continue

        counts = raw.value_counts()
        if counts.empty:
            continue

        label = series_labels.get(sid, sid)

        if len(counts) <= 10:
            fig = px.pie(
                names=counts.index.astype(str),
                values=counts.values,
                title=f"{label} – Value Distribution"
            )
            name = f"{sid}_value_pie"
        else:
            fig = px.bar(
                x=counts.index.astype(str)[:15],
                y=counts.values[:15],
                title=f"{label} – Top Values"
            )
            name = f"{sid}_value_bar"

        html = os.path.join(output_dir, f"all_series_plot.html")
        png = os.path.join(output_dir, f"all_series_plot.png")
        fig.write_html(html, include_plotlyjs="cdn")
        safe_write_image(fig, png, **IMG)
        paths.append(html)

    return paths


def build_report(report_path, title, df, results, visualizations):
    lines = [
        f"# {title}",
        f"Generated: {pd.Timestamp.now()}",
        f"Series analyzed: {len(results)}",
        f"Time points: {len(df)}",
        "\n---\n",
    ]

    for r in results:
        lines.extend([
            f"## {r['Series']}",
            f"Severity: **{r['Severity']}**",
            f"Mean={r['Mean']:.2f}, Std={r['Std']:.2f}, CV={r['CV']:.2f}",
            f"Growth={r['Growth']:.2f}%, Recent Change={r['RecentChange']:.2f}%",
            f"Anomalies={r['Anomalies']}, Seasonality={r['Seasonality']}",
            f"Insights: {'; '.join(r['Insights']) or 'None'}",
            ""
        ])

    lines.append("## Visualizations")
    for v in visualizations:
        lines.append(f"- [{os.path.basename(v)}]({v})")

    with open(report_path, "w") as f:
        f.write("\n".join(lines))

def run_flux_report(csv_path, output_dir, title="Advanced Time-Series Analysis Report", importance_threshold=0.0):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    report_path = os.path.join(output_dir, "influx_analysis_report.md")

    df, series_labels, df_raw = load_and_prepare_data(csv_path)

    results = []
    for col in df.columns:
        metrics = analyze_series(df[col])
        if not metrics:
            continue
        importance = calculate_importance(metrics)
        if importance < importance_threshold:
            continue

        results.append({
            "Series": col,
            "Mean": metrics["mean"],
            "Std": metrics["std"],
            "CV": metrics["cv"],
            "Growth": metrics["growth_pct"],
            "RecentChange": metrics["recent_change_pct"],
            "Slope": metrics["trend_slope_per_day"],
            "Anomalies": metrics["anomaly_count"],
            "Seasonality": metrics["seasonality"],
            "Importance": importance,
            "Severity": classify_signal(importance),
            "Insights": generate_insights(metrics)
        })

    summary_df = pd.DataFrame(results)
    visuals = create_visualizations(df, summary_df, df_raw, series_labels, output_dir)
    build_report(report_path, title, df, results, visuals)

    with open(os.path.join(output_dir, "report_summary.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    return {
        "report_path": report_path,
        "series_analyzed": len(results),
        "top_series": [r["Series"] for r in results[:5]],
        "visualizations": visuals,
        "summary_stats": {
            "average_importance": float(summary_df["Importance"].mean()) if not summary_df.empty else 0
        }
    }
