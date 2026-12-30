import html

import streamlit as st
import pandas as pd
from pathlib import Path
from PIL import Image
from streamlit_autorefresh import st_autorefresh

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Smart Traffic Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "violation_log.csv"
EVIDENCE_DIR = BASE_DIR / "violations_evidence"

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .main {
        background: #0b0f19;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    .hero {
        padding: 24px 28px;
        border-radius: 18px;
        background: linear-gradient(135deg, #151b2b, #0f1725);
        border: 1px solid #293247;
        margin-bottom: 24px;
    }

    .hero-title {
        font-size: 34px;
        font-weight: 800;
        margin: 0;
    }

    .hero-subtitle {
        color: #aeb8ca;
        font-size: 15px;
        margin-top: 8px;
    }

    .metric-card {
        background: #151a26;
        border: 1px solid #293247;
        border-radius: 16px;
        padding: 18px;
        min-height: 120px;
    }

    .metric-label {
        color: #9ca8bb;
        font-size: 14px;
        font-weight: 600;
    }

    .metric-value {
        font-size: 30px;
        font-weight: 800;
        margin-top: 8px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 750;
        margin-top: 28px;
        margin-bottom: 14px;
    }

    .status {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        background: #17351f;
        border: 1px solid #2f7542;
        color: #8ee0a3;
        font-size: 13px;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: #151a26;
        border: 1px solid #293247;
        padding: 14px;
        border-radius: 16px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #293247;
        border-radius: 12px;
    }

    .live-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 7px 13px;
        border-radius: 999px;
        background: rgba(46, 204, 113, 0.12);
        border: 1px solid rgba(46, 204, 113, 0.45);
        color: #78dfa0;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 0.04em;
    }

    .live-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #55df89;
        box-shadow: 0 0 14px #55df89;
    }

    .latest-card {
        background: linear-gradient(135deg, #17243a, #111827);
        border: 1px solid #314662;
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-title">🚦 AI Smart Traffic Monitoring System</div>
        <div class="hero-subtitle">
            Real-time YOLO detection • Vehicle tracking • Violation evidence • OCR analytics
        </div>
        <div style="margin-top: 14px;"><span class="live-badge"><span class="live-dot"></span> LIVE DASHBOARD</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Exhibition Controls")

    auto_refresh = st.toggle("Live auto-refresh", value=True)
    refresh_interval = st.select_slider(
        "Refresh interval",
        options=[3, 5, 10, 15],
        value=5,
        format_func=lambda seconds: f"{seconds}s",
        disabled=not auto_refresh,
    )

    if st.button("🔄 Refresh Now", use_container_width=True):
        st.rerun()

    if auto_refresh:
        st_autorefresh(interval=refresh_interval * 1000, key="exhibition_dashboard_refresh")

    st.divider()

    st.subheader("System Status")

    if CSV_FILE.exists():
        st.markdown('<span class="status">● Violation Log Connected</span>',
                    unsafe_allow_html=True)
    else:
        st.warning("violation_log.csv not found.")

    st.write("")
    st.caption(f"Log file: {CSV_FILE.name}")
    st.caption(f"Evidence folder: {EVIDENCE_DIR.name}")

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
if CSV_FILE.exists():
    try:
        df = pd.read_csv(CSV_FILE)
    except Exception as e:
        st.error(f"Unable to read violation_log.csv: {e}")
        st.stop()
else:
    df = pd.DataFrame(
        columns=[
            "Timestamp",
            "Vehicle_ID",
            "Violation_Type",
            "Value",
            "License_Plate",
            "Photo_File",
        ]
    )

# Normalize column names
df.columns = [str(col).strip() for col in df.columns]

# Make sure expected columns exist
expected_columns = [
    "Timestamp",
    "Vehicle_ID",
    "Violation_Type",
    "Value",
    "License_Plate",
    "Photo_File",
]

for col in expected_columns:
    if col not in df.columns:
        df[col] = None

# Clean violation type
df["Violation_Type"] = (
    df["Violation_Type"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
)

# ---------------------------------------------------------
# LIVE LATEST EVENT
# ---------------------------------------------------------
if not df.empty:
    latest = df.iloc[-1]
    latest_type = str(latest.get("Violation_Type", "Unknown"))
    latest_vehicle = str(latest.get("Vehicle_ID", "N/A"))
    latest_plate = str(latest.get("License_Plate", "N/A"))
    latest_time = str(latest.get("Timestamp", "N/A"))
    st.markdown(
        f"""
        <div class="latest-card">
            <div style="color:#91a4be;font-size:13px;font-weight:700;">LATEST DETECTION</div>
            <div style="font-size:22px;font-weight:800;margin-top:5px;">
                {html.escape(latest_type)} <span style="color:#8bd8ff;">• Vehicle {html.escape(latest_vehicle)}</span>
            </div>
            <div style="color:#aeb8ca;margin-top:5px;">
                Plate: <b>{html.escape(latest_plate)}</b> &nbsp;|&nbsp; {html.escape(latest_time)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------
total_violations = len(df)

unique_vehicle_ids = (
    df["Vehicle_ID"]
    .dropna()
    .astype(str)
    .nunique()
)

def count_violation(keyword):
    return int(
        df["Violation_Type"]
        .str.lower()
        .str.contains(keyword.lower(), na=False)
        .sum()
    )

wrong_way = count_violation("wrong way")
overspeed = count_violation("overspeed")
helmet = count_violation("helmet")
seatbelt = count_violation("seatbelt")
overloading = count_violation("overload")

# ---------------------------------------------------------
# KPI CARDS
# ---------------------------------------------------------
st.markdown('<div class="section-title">📊 Traffic Violation Overview</div>',
            unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Total Violations", total_violations)

with c2:
    st.metric("Vehicles Involved", unique_vehicle_ids)

with c3:
    st.metric("Wrong-Way", wrong_way)

with c4:
    st.metric("Overspeed", overspeed)

c5, c6, c7, c8 = st.columns(4)

with c5:
    st.metric("Helmet Violations", helmet)

with c6:
    st.metric("Seatbelt Violations", seatbelt)

with c7:
    st.metric("Overloading", overloading)

with c8:
    readable_plates = int(
        df["License_Plate"]
        .fillna("")
        .astype(str)
        .str.upper()
        .ne("UNREADABLE")
        .sum()
    )
    st.metric("Readable Plates", readable_plates)

# ---------------------------------------------------------
# CHARTS
# ---------------------------------------------------------
st.markdown('<div class="section-title">📈 Violation Analytics</div>',
            unsafe_allow_html=True)

left, right = st.columns(2)

with left:
    st.subheader("Violations by Type")

    if not df.empty:
        type_counts = (
            df["Violation_Type"]
            .value_counts()
            .rename_axis("Violation Type")
            .reset_index(name="Count")
        )

        st.bar_chart(
            type_counts.set_index("Violation Type"),
            use_container_width=True,
        )
    else:
        st.info("No violation data available yet.")

with right:
    st.subheader("Violation Distribution")

    if not df.empty:
        type_counts = df["Violation_Type"].value_counts()

        st.dataframe(
            type_counts.rename("Count").to_frame(),
            use_container_width=True,
            height=300,
        )
    else:
        st.info("No violation data available yet.")

# ---------------------------------------------------------
# VIOLATION DATABASE
# ---------------------------------------------------------
st.markdown('<div class="section-title">🗃️ Violation Database</div>',
            unsafe_allow_html=True)

if not df.empty:
    filter_options = ["All"] + sorted(df["Violation_Type"].dropna().unique().tolist())
    selected_type = st.selectbox("Filter violation type", filter_options, label_visibility="collapsed")

    display_columns = [
        "Timestamp",
        "Vehicle_ID",
        "Violation_Type",
        "Value",
        "License_Plate",
        "Photo_File",
    ]

    display_df = df[display_columns].copy()
    if selected_type != "All":
        display_df = display_df[display_df["Violation_Type"] == selected_type]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=330,
    )
else:
    st.info(
        "No violations have been recorded yet. "
        "Run main.py and allow the system to process the traffic video."
    )

# ---------------------------------------------------------
# RECENT EVIDENCE
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">📸 Recent Evidence Snapshots</div>',
    unsafe_allow_html=True,
)

if not df.empty:
    recent_df = df.tail(6).iloc[::-1]

    image_columns = st.columns(3)
    shown = 0

    for _, row in recent_df.iterrows():
        photo_value = row.get("Photo_File")

        if pd.isna(photo_value) or not str(photo_value).strip():
            continue

        photo_path = BASE_DIR / str(photo_value)

        if not photo_path.exists():
            continue

        with image_columns[shown % 3]:
            try:
                st.image(
                    Image.open(photo_path),
                    use_container_width=True,
                    caption=(
                        f"{row.get('Violation_Type', 'Violation')} | "
                        f"Vehicle ID: {row.get('Vehicle_ID', 'N/A')} | "
                        f"Plate: {row.get('License_Plate', 'N/A')}"
                    ),
                )
            except Exception:
                st.warning(f"Could not display: {photo_path.name}")

        shown += 1

    if shown == 0:
        st.info("No evidence images found in the evidence folder.")
else:
    st.info("Evidence snapshots will appear here after a violation is detected.")

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()

st.caption(
    "AI Smart Traffic Monitoring System • YOLO Object Detection • "
    "OCR License Plate Processing • Automated Violation Evidence"
)
