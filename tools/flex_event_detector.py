import os
from dotenv import load_dotenv
from influxdb_client import InfluxDBClient
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Optional

load_dotenv()

INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
ORG = os.getenv("INFLUX_ORG")
INFLUX_URL = os.getenv("INFLUX_URL")

MEASUREMENT = ""
FIELD = ""

TIME_COL = "_time"
VALUE_COL = "_value"
SITE_COL = "unit_serial"

WINDOW = 6                      
MIN_EVENT_POINTS = 2
MIN_PERSISTENCE = 2
MIN_ABS_DELTA = 0.01            
MAX_REBOUND_GAP_MINUTES = 1440  

BASE_CONTAMINATION = 0.08

client = InfluxDBClient(
    url=INFLUX_URL,
    token=INFLUX_TOKEN,
    org=ORG
)

def load_influx(
    bucket: str,
    start: str,
    stop: str,
    every: str,
    unit_serial: Optional[str] = None
) -> pd.DataFrame:

    unit_filter = (
        f'|> filter(fn: (r) => r["unit_serial"] == "{unit_serial}")'
        if unit_serial else ""
    )

    query = f"""
    from(bucket: "{bucket}")
      |> range(start: {start}, stop: {stop})
      |> filter(fn: (r) => r["_measurement"] == "{MEASUREMENT}")
      |> filter(fn: (r) => r["_field"] == "{FIELD}")
      {unit_filter}
      |> aggregateWindow(every: {every}, fn: mean, createEmpty: false)
      |> yield(name: "mean")
    """

    df = client.query_api().query_data_frame(query)

    return (
        df[[TIME_COL, VALUE_COL, SITE_COL]]
        .dropna()
        .sort_values([SITE_COL, TIME_COL])
    )

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["delta"] = df.groupby(SITE_COL)[VALUE_COL].diff()

    baseline = (
        df.groupby(SITE_COL)[VALUE_COL]
        .transform("median")
        .abs() + 1e-6
    )
    df["pct_change"] = df["delta"] / baseline

    df["neg_delta"] = df["delta"].clip(upper=0)
    df["pos_delta"] = df["delta"].clip(lower=0)

    df["rolling_mean"] = (
        df.groupby(SITE_COL)[VALUE_COL]
        .rolling(WINDOW)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["rolling_std"] = (
        df.groupby(SITE_COL)[VALUE_COL]
        .rolling(WINDOW)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["ramp_rate"] = df["delta"] / (df["rolling_std"] + 1e-6)

    df["direction"] = np.sign(df["delta"])
    df["dir_change"] = (
        df.groupby(SITE_COL)["direction"]
        .diff()
        .fillna(0)
        .ne(0)
    )

    df["direction_streak"] = (
        df.groupby(SITE_COL)["dir_change"].cumsum()
    )

    return df.dropna()

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["anomaly"] = False
    df["anomaly_score"] = 0.0

    features = [
        "delta",
        "neg_delta",
        "pos_delta",
        "pct_change",
        "rolling_std",
        "ramp_rate",
    ]

    for site, site_df in df.groupby(SITE_COL):
        if len(site_df) < 30:
            continue

        if site_df["rolling_std"].std() < 1e-3:
            continue

        contamination = min(0.15, max(0.02, 5 / len(site_df)))

        X = site_df[features].replace([np.inf, -np.inf], 0)
        X_scaled = StandardScaler().fit_transform(X)

        model = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=42,
        )

        model.fit(X_scaled)
        scores = -model.score_samples(X_scaled)
        threshold = np.percentile(scores, 92)

        anomalies = scores > threshold

        df.loc[site_df.index, "anomaly"] = anomalies
        df.loc[site_df.index, "anomaly_score"] = scores

        if anomalies.mean() > 0.3:
            median_load = site_df[VALUE_COL].median()
            fallback = site_df["delta"].abs() > (MIN_ABS_DELTA * median_load)
            df.loc[site_df.index, "anomaly"] = fallback

    return df

def extract_flex_events(df: pd.DataFrame) -> pd.DataFrame:
    events = []

    for site, site_df in df.groupby(SITE_COL):
        site_df = site_df.sort_values(TIME_COL).reset_index(drop=True)
        median_load = site_df[VALUE_COL].median()
        delta_threshold = MIN_ABS_DELTA * median_load

        in_event = False
        start_idx = None
        flex_type = None

        for i in range(MIN_PERSISTENCE, len(site_df)):
            delta = site_df.loc[i, "delta"]
            recent_anoms = site_df.loc[i - MIN_PERSISTENCE:i, "anomaly"].mean()

            if (
                not in_event
                and recent_anoms >= 0.66
                and abs(delta) >= delta_threshold
            ):
                in_event = True
                start_idx = i - 1
                flex_type = "DOWN_FLEX" if delta < 0 else "UP_FLEX"

            elif in_event:
                same_dir = (
                    (flex_type == "DOWN_FLEX" and delta < 0)
                    or (flex_type == "UP_FLEX" and delta > 0)
                )

                if same_dir:
                    continue

                event_df = site_df.loc[start_idx:i - 1]
                if len(event_df) >= MIN_EVENT_POINTS:
                    events.append(
                        build_event(site, event_df, flex_type, delta_threshold)
                    )

                in_event = False
                start_idx = None
                flex_type = None

        if in_event and start_idx is not None:
            event_df = site_df.loc[start_idx:]
            events.append(
                build_event(site, event_df, flex_type, delta_threshold)
            )

    events_df = pd.DataFrame(events)
    if events_df.empty:
        return events_df

    events_df["rebound_to"] = pd.NaT

    for i, row in events_df.iterrows():
        if row["flex_type"] != "DOWN_FLEX":
            continue

        later = events_df.iloc[i + 1 :]
        ups = later[later["flex_type"] == "UP_FLEX"]

        if not ups.empty:
            gap = (
                ups.iloc[0]["event_start"] - row["event_end"]
            ).total_seconds() / 60

            if gap <= MAX_REBOUND_GAP_MINUTES:
                events_df.loc[i, "rebound_to"] = ups.iloc[0]["event_end"]

    return events_df

def build_event(site, df, flex_type, delta_threshold):
    start_val = df.iloc[0][VALUE_COL]
    end_val = df.iloc[-1][VALUE_COL]

    confidence = (
        0.4 * (df["delta"].abs() >= delta_threshold).mean()
        + 0.3 * df["anomaly"].mean()
        + 0.3 * min(len(df) / 6, 1)
    )

    quality = (
        "HIGH" if confidence > 0.7 else
        "MEDIUM" if confidence > 0.4 else
        "LOW"
    )

    reasons = []
    if df["anomaly"].mean() > 0.5:
        reasons.append("ANOMALOUS_RAMP")
    if flex_type == "DOWN_FLEX":
        reasons.append("SUSTAINED_DROP")
    if flex_type == "UP_FLEX":
        reasons.append("RECOVERY")

    return {
        "site": site,
        "flex_type": flex_type,
        "event_start": df.iloc[0][TIME_COL],
        "event_end": df.iloc[-1][TIME_COL],
        "duration_minutes": (
            df.iloc[-1][TIME_COL] - df.iloc[0][TIME_COL]
        ).total_seconds() / 60,
        "flex_magnitude_mw": abs(start_val - end_val),
        "start_value": start_val,
        "nadir_value": df[VALUE_COL].min(),
        "peak_value": df[VALUE_COL].max(),
        "end_value": end_val,
        "confidence": round(confidence, 2),
        "quality": quality,
        "reason": ",".join(reasons),
    }

def detect_flex_events(
    bucket: str,
    start: str,
    stop: str,
    every: str,
    unit_serial: Optional[str] = None
) -> pd.DataFrame:

    print("Loading data...")
    df = load_influx(bucket, start, stop, every, unit_serial)

    print("Building features...")
    df = build_features(df)

    print("Detecting anomalies...")
    df = detect_anomalies(df)

    print("Extracting flex events...")
    events = extract_flex_events(df)

    df.to_csv("debug_flex_features.csv", index=False)
    return events



def runFlexEvent():

    events = detect_flex_events(
        bucket="buses",
        start="-120d",
        stop="now()",
        every="12h",
        unit_serial=None
    )

    if events.empty:
        print("No flex events detected.")
    else:
        events.to_csv("flex_events_detected.csv", index=False)

        print(events)
    return "Flex events report has been generated"
