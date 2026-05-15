"""
🌾 AI-Based Smart Agriculture Crop Recommendation System  (v2 – Secure)
==========================================================================
Author  : AI/ML Engineer
Stack   : Python · Scikit-learn · Streamlit · OpenWeatherMap API · ReportLab

Security:
  • API key loaded via st.secrets["OWM_API_KEY"] — never hardcoded
  • secrets.toml is excluded from version control via .gitignore
  • For Streamlit Cloud: set OWM_API_KEY in App Settings → Secrets
"""

# ──────────────────────────────────────────────
# Standard imports
# ──────────────────────────────────────────────
import io
import os
import warnings
import datetime

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from pathlib import Path

# PDF generation
from reportlab.lib             import colors
from reportlab.lib.pagesizes   import A4
from reportlab.lib.styles      import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units       import cm
from reportlab.platypus        import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODEL_PATH = BASE_DIR / "crop_model.pkl"
DATA_DIR   = BASE_DIR   # CSVs live beside app.py

# ──────────────────────────────────────────────
# 🔐 Secure API Key via Streamlit Secrets
# ──────────────────────────────────────────────
# Local dev  → .streamlit/secrets.toml  (never committed to git)
# Cloud      → Streamlit Cloud App Settings → Secrets
# ──────────────────────────────────────────────
try:
    OWM_API_KEY = st.secrets["OWM_API_KEY"]
except (KeyError, FileNotFoundError):
    OWM_API_KEY = None   # Weather feature gracefully disabled if key is missing

OWM_URL = "https://api.openweathermap.org/data/2.5/weather"


# ══════════════════════════════════════════════
# SECTION 1 – DATA PREPROCESSING
# ══════════════════════════════════════════════

def load_and_preprocess() -> pd.DataFrame:
    """
    Load all three CSVs, standardise column names, merge,
    deduplicate, drop nulls, and return a clean DataFrame.
    """

    def standardise(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "Nitrogen":    "N",
            "Phosphorus":  "P",
            "Potassium":   "K",
            "Temperature": "temperature",
            "Humidity":    "humidity",
            "pH_Value":    "ph",
            "Rainfall":    "rainfall",
            "Crop":        "label",
        }
        df = df.rename(columns=rename_map)
        df["label"] = df["label"].str.strip().str.lower()
        return df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]]

    csv_files = [
        DATA_DIR / "Crop_recommendation__1_.csv",
        DATA_DIR / "Crop_Recommendation__2_.csv",
        DATA_DIR / "Crop_recommendation.csv",
    ]

    frames = [standardise(pd.read_csv(p)) for p in csv_files if p.exists()]
    combined = pd.concat(frames, ignore_index=True)
    combined.drop_duplicates(inplace=True)
    combined.dropna(inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined


# ══════════════════════════════════════════════
# SECTION 2 – MODEL TRAINING
# ══════════════════════════════════════════════

def train_model(df: pd.DataFrame):
    """Train a Random Forest Classifier, persist it, and return (model, encoder, accuracy)."""
    from sklearn.ensemble        import RandomForestClassifier
    from sklearn.metrics         import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing   import LabelEncoder

    FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X  = df[FEATURE_COLS].values
    le = LabelEncoder()
    y  = le.fit_transform(df["label"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))

    joblib.dump({"model": clf, "encoder": le, "accuracy": acc}, MODEL_PATH)
    return clf, le, acc


def get_model():
    """Load persisted model or train fresh if not found."""
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        return bundle["model"], bundle["encoder"], bundle["accuracy"]
    return train_model(load_and_preprocess())


# ══════════════════════════════════════════════
# SECTION 3 – PREDICTION ENGINE
# ══════════════════════════════════════════════

def predict_crop(model, encoder, n, p, k, temp, humidity, ph, rainfall) -> str:
    """Return the predicted crop label for given input values."""
    features = np.array([[n, p, k, temp, humidity, ph, rainfall]])
    idx      = model.predict(features)[0]
    return encoder.inverse_transform([idx])[0]


# ══════════════════════════════════════════════
# SECTION 4 – AI RECOMMENDATION LAYER
# ══════════════════════════════════════════════

CROP_INFO = {
    "rice":         {"emoji": "🌾", "season": "Kharif (June - November)",             "profit": "Rs.35,000 - Rs.55,000 per acre",       "why": "Rice thrives in high humidity, heavy rainfall, and warm temperatures. Your soil's nitrogen content is ideal for this water-intensive crop."},
    "maize":        {"emoji": "🌽", "season": "Kharif & Rabi (varies by region)",     "profit": "Rs.25,000 - Rs.45,000 per acre",       "why": "Maize prefers well-drained soil with moderate NPK levels. Your inputs match the warm, moderate-humidity profile this crop demands."},
    "chickpea":     {"emoji": "🫘", "season": "Rabi (October - March)",               "profit": "Rs.30,000 - Rs.50,000 per acre",       "why": "Chickpea is a legume that fixes its own nitrogen and grows well in cool, dry conditions - a perfect match for your pH and rainfall readings."},
    "kidneybeans":  {"emoji": "🫘", "season": "Kharif (July - October)",              "profit": "Rs.28,000 - Rs.48,000 per acre",       "why": "Kidney beans flourish in loamy soil with moderate phosphorus and potassium. Your fertility readings are spot-on for a healthy bean crop."},
    "pigeonpeas":   {"emoji": "🌿", "season": "Kharif (June - October)",              "profit": "Rs.22,000 - Rs.40,000 per acre",       "why": "Pigeon peas are drought-tolerant legumes suited to low-rainfall areas with well-balanced NPK, matching your current soil profile."},
    "mothbeans":    {"emoji": "🌱", "season": "Kharif (June - September)",            "profit": "Rs.18,000 - Rs.32,000 per acre",       "why": "Moth beans are highly drought-resistant and thrive in sandy soils with lower humidity - aligning with your environmental readings."},
    "mungbean":     {"emoji": "🫘", "season": "Kharif (June - September)",            "profit": "Rs.20,000 - Rs.38,000 per acre",       "why": "Mung bean grows quickly in warm, moist conditions with neutral pH - your soil and climate data are a strong match."},
    "blackgram":    {"emoji": "🫘", "season": "Kharif & Rabi",                        "profit": "Rs.22,000 - Rs.40,000 per acre",       "why": "Black gram thrives in moderate humidity and warm temperatures with neutral-to-slightly-acidic pH, matching your field conditions."},
    "lentil":       {"emoji": "🍃", "season": "Rabi (October - April)",               "profit": "Rs.24,000 - Rs.42,000 per acre",       "why": "Lentil prefers cool, dry conditions and well-drained soil. Your lower rainfall and NPK values make it an excellent choice."},
    "pomegranate":  {"emoji": "🍎", "season": "Year-round (peaks Feb-Mar, Aug-Sep)",  "profit": "Rs.80,000 - Rs.1,50,000 per acre",     "why": "Pomegranate is a high-value fruit crop suited to semi-arid conditions with low humidity and moderate soil fertility - perfectly matching your data."},
    "banana":       {"emoji": "🍌", "season": "Year-round (12-15 months cycle)",      "profit": "Rs.60,000 - Rs.1,20,000 per acre",     "why": "Banana needs high potassium, warm temperatures, and regular moisture. Your K and humidity readings indicate ideal conditions."},
    "mango":        {"emoji": "🥭", "season": "Summer (March - June)",                "profit": "Rs.70,000 - Rs.1,30,000 per acre",     "why": "Mango trees love hot summers and a dry spell before flowering. Your temperature and rainfall pattern fits this premium fruit crop well."},
    "grapes":       {"emoji": "🍇", "season": "Winter-Summer (Jan - May)",            "profit": "Rs.1,00,000 - Rs.2,00,000 per acre",   "why": "Grapes demand well-drained soil, low humidity, and ample sunlight. Your soil pH and moderate NPK are ideal for viticulture."},
    "watermelon":   {"emoji": "🍉", "season": "Summer (Feb - June)",                  "profit": "Rs.40,000 - Rs.80,000 per acre",       "why": "Watermelon thrives in sandy loam, high temperature, and moderate NPK levels - conditions that match your submitted readings."},
    "muskmelon":    {"emoji": "🍈", "season": "Summer (Feb - May)",                   "profit": "Rs.35,000 - Rs.65,000 per acre",       "why": "Muskmelon needs warm temperatures, low humidity, and well-aerated soil. Your environmental data aligns well with this crop."},
    "apple":        {"emoji": "🍏", "season": "Autumn (Aug - Oct, high altitude)",    "profit": "Rs.1,50,000 - Rs.3,00,000 per acre",   "why": "Apple requires cool temperatures and a chilling period. Your temperature and pH readings suit high-altitude apple cultivation."},
    "orange":       {"emoji": "🍊", "season": "Winter (Nov - Feb)",                   "profit": "Rs.60,000 - Rs.1,10,000 per acre",     "why": "Orange trees thrive in subtropical climates with moderate humidity and slightly acidic soil - matching your field conditions."},
    "papaya":       {"emoji": "🍑", "season": "Year-round (9-10 months cycle)",       "profit": "Rs.50,000 - Rs.90,000 per acre",       "why": "Papaya grows fast in warm, humid conditions with good drainage. Your potassium and temperature readings are favourable."},
    "coconut":      {"emoji": "🥥", "season": "Year-round (perennial)",               "profit": "Rs.40,000 - Rs.75,000 per acre",       "why": "Coconut palms love high humidity, coastal warmth, and well-drained sandy loam - matching your climate and soil inputs."},
    "cotton":       {"emoji": "🌸", "season": "Kharif (May - December)",              "profit": "Rs.30,000 - Rs.55,000 per acre",       "why": "Cotton prefers high temperatures, moderate rainfall, and well-drained soil. Your NPK and climate data indicate suitability."},
    "jute":         {"emoji": "🌿", "season": "Kharif (March - June, harvest Aug-Sep)","profit": "Rs.20,000 - Rs.35,000 per acre",      "why": "Jute flourishes in high humidity, warm temperatures, and alluvial soil - your readings align with the crop's classic growing environment."},
    "coffee":       {"emoji": "☕", "season": "Year-round (perennial, harvest Nov-Feb)","profit": "Rs.80,000 - Rs.1,50,000 per acre",    "why": "Coffee thrives in tropical highlands with moderate temperature, high humidity, and acidic soil - a strong match with your submitted values."},
}

DEFAULT_INFO = {
    "emoji":  "🌱",
    "season": "Season varies by region",
    "profit": "Rs.20,000 - Rs.60,000 per acre (estimated)",
    "why":    "Based on your soil and climate readings, this crop is the best statistical match from our trained model.",
}

def get_crop_recommendation(crop_name: str) -> dict:
    return CROP_INFO.get(crop_name.lower(), DEFAULT_INFO)


# ══════════════════════════════════════════════
# SECTION 5 – WEATHER API
# ══════════════════════════════════════════════

def fetch_weather(city: str) -> dict:
    """
    Call OpenWeatherMap current-weather endpoint.
    Returns dict with keys: temperature, humidity, description, city_name
    Raises ValueError with a user-friendly message on any failure.
    """
    if OWM_API_KEY is None:
        raise ValueError(
            "OWM_API_KEY not configured. "
            "Add it to .streamlit/secrets.toml (local) or Streamlit Cloud Secrets (deployed)."
        )

    if not city.strip():
        raise ValueError("Please enter a city name.")

    try:
        resp = requests.get(
            OWM_URL,
            params={"q": city.strip(), "appid": OWM_API_KEY, "units": "metric"},
            timeout=6,
        )
    except requests.exceptions.ConnectionError:
        raise ValueError("No internet connection. Please check your network and try again.")
    except requests.exceptions.Timeout:
        raise ValueError("Weather API timed out. Please try again in a moment.")

    if resp.status_code == 401:
        raise ValueError("Invalid API key. Check OWM_API_KEY in your secrets configuration.")
    if resp.status_code == 404:
        raise ValueError(f"City '{city}' not found. Check spelling or try a nearby city.")
    if resp.status_code != 200:
        raise ValueError(f"Weather API error (HTTP {resp.status_code}). Please try again later.")

    data = resp.json()
    return {
        "temperature": round(data["main"]["temp"], 1),
        "humidity":    round(data["main"]["humidity"], 1),
        "description": data["weather"][0]["description"].title(),
        "city_name":   data["name"] + ", " + data["sys"]["country"],
    }


# ══════════════════════════════════════════════
# SECTION 6 – PDF REPORT GENERATION
# ══════════════════════════════════════════════

def generate_pdf_report(
    city,
    N, P, K,
    temperature, humidity, ph, rainfall,
    crop, info,
    accuracy,
) -> bytes:
    """
    Build a professional PDF report using ReportLab and return raw bytes
    so Streamlit can offer it as a download without writing to disk.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm,   bottomMargin=2*cm,
    )
    styles = getSampleStyleSheet()

    # Colour palette
    GREEN       = colors.HexColor("#1a6b3c")
    LIGHT_GREEN = colors.HexColor("#d1fae5")
    DARK_GREY   = colors.HexColor("#374151")

    # Custom styles
    title_style = ParagraphStyle(
        "Title2", parent=styles["Title"],
        textColor=GREEN, fontSize=22, spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle", parent=styles["Normal"],
        textColor=colors.HexColor("#6b7280"), fontSize=10, spaceAfter=2,
    )
    section_style = ParagraphStyle(
        "Section", parent=styles["Heading2"],
        textColor=GREEN, fontSize=13, spaceBefore=14, spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body2", parent=styles["Normal"],
        textColor=DARK_GREY, fontSize=10, leading=15,
    )
    crop_style = ParagraphStyle(
        "CropName", parent=styles["Normal"],
        textColor=GREEN, fontSize=26, fontName="Helvetica-Bold",
        spaceAfter=4, alignment=1,
    )
    note_style = ParagraphStyle(
        "Note", parent=styles["Normal"],
        textColor=colors.HexColor("#6b7280"), fontSize=8, leading=12,
    )

    def hr():
        return HRFlowable(width="100%", thickness=1,
                          color=colors.HexColor("#d4edda"), spaceAfter=8)

    story = []
    generated_on = datetime.datetime.now().strftime("%d %B %Y, %I:%M %p")

    # ── Header ───────────────────────────────
    story.append(Paragraph("Smart Crop Recommendation Report", title_style))
    story.append(Paragraph(
        f"Generated on {generated_on}  |  Model Accuracy: {accuracy*100:.1f}%",
        subtitle_style,
    ))
    if city:
        story.append(Paragraph(f"Location: {city}", subtitle_style))
    story.append(Spacer(1, 0.3*cm))
    story.append(hr())

    # ── Predicted Crop ────────────────────────
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(f"{info['emoji']}  {crop.title()}", crop_style))
    story.append(Paragraph(
        "Recommended Crop for Your Field",
        ParagraphStyle("CropSub", parent=styles["Normal"],
                       textColor=colors.HexColor("#6b7280"),
                       fontSize=11, alignment=1, spaceAfter=10),
    ))
    story.append(hr())

    # ── Recommendation Details ────────────────
    story.append(Paragraph("Recommendation Details", section_style))

    metrics_data = [
        ["Metric", "Value"],
        ["Estimated Profit",    info["profit"]],
        ["Best Growing Season", info["season"]],
    ]
    metrics_table = Table(metrics_data, colWidths=[5.5*cm, 12*cm])
    metrics_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREEN]),
        ("GRID",         (0, 0), (-1, -1), 0.5, colors.HexColor("#a7d9b9")),
        ("TOPPADDING",   (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 7),
        ("LEFTPADDING",  (0, 0), (-1, -1), 10),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 0.4*cm))

    # Why this crop?
    story.append(Paragraph("Why This Crop?", section_style))
    story.append(Paragraph(info["why"], body_style))
    story.append(Spacer(1, 0.4*cm))
    story.append(hr())

    # ── Input Parameters ──────────────────────
    story.append(Paragraph("Field Input Parameters", section_style))

    params_data = [
        ["Parameter",      "Value",         "Unit"],
        ["Nitrogen (N)",   str(N),           "kg/ha"],
        ["Phosphorus (P)", str(P),           "kg/ha"],
        ["Potassium (K)",  str(K),           "kg/ha"],
        ["Temperature",    str(temperature), "Celsius"],
        ["Humidity",       str(humidity),    "%"],
        ["pH Value",       str(ph),          "-"],
        ["Rainfall",       str(rainfall),    "mm"],
    ]
    params_table = Table(params_data, colWidths=[6*cm, 5*cm, 6.5*cm])
    params_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREEN]),
        ("GRID",         (0, 0), (-1, -1), 0.5, colors.HexColor("#a7d9b9")),
        ("TOPPADDING",   (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 7),
        ("LEFTPADDING",  (0, 0), (-1, -1), 10),
        ("ALIGN",        (1, 1), (1, -1), "CENTER"),
    ]))
    story.append(params_table)
    story.append(Spacer(1, 0.6*cm))
    story.append(hr())

    # Footer note
    story.append(Paragraph(
        "This report was generated by the AI-Based Smart Agriculture Crop Recommendation System. "
        "Predictions are based on a Random Forest model trained on 2,200+ field records across 22 crops. "
        "Always consult your local agricultural extension officer before making final crop decisions.",
        note_style,
    ))

    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════
# SECTION 7 – STREAMLIT UI
# ══════════════════════════════════════════════

st.set_page_config(
    page_title="Smart Crop Advisor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero {
    background: linear-gradient(135deg, #1a6b3c 0%, #2d9e5f 50%, #52c27e 100%);
    border-radius: 18px; padding: 2.5rem 2rem 2rem 2rem;
    color: white; margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(26,107,60,0.25);
}
.hero h1 { font-size: 2.2rem; font-weight: 700; margin: 0; }
.hero p  { font-size: 1.05rem; opacity: 0.9; margin-top: 0.4rem; }

.section-title {
    font-size: 1.1rem; font-weight: 600; color: #1a6b3c;
    border-left: 4px solid #2d9e5f; padding-left: 0.7rem; margin-bottom: 1rem;
}

.weather-card {
    background: linear-gradient(135deg, #0ea5e9, #38bdf8);
    border-radius: 14px; padding: 1rem 1.4rem; color: white;
    margin-bottom: 1rem; box-shadow: 0 4px 16px rgba(14,165,233,0.25);
}
.weather-card .wc-city  { font-size: 0.82rem; opacity: 0.85; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; }
.weather-card .wc-vals  { display: flex; gap: 2rem; margin-top: 0.4rem; }
.weather-card .wc-item  { text-align: center; }
.weather-card .wc-num   { font-size: 1.6rem; font-weight: 700; }
.weather-card .wc-label { font-size: 0.75rem; opacity: 0.85; }

.result-main {
    background: linear-gradient(135deg, #1a6b3c, #2d9e5f);
    border-radius: 16px; padding: 2rem; color: white;
    text-align: center; margin-bottom: 1.2rem;
    box-shadow: 0 6px 24px rgba(26,107,60,0.2);
}
.result-main .crop-emoji { font-size: 4.5rem; }
.result-main .crop-name  { font-size: 2rem; font-weight: 700; margin: 0.3rem 0; text-transform: capitalize; }
.result-main .crop-sub   { opacity: 0.85; font-size: 1rem; }

.info-card {
    background: white; border: 1px solid #d4edda; border-radius: 14px;
    padding: 1.2rem 1.4rem; margin-bottom: 0.8rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.info-card .ic-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: #6b7280; font-weight: 600; }
.info-card .ic-value { font-size: 1.15rem; font-weight: 700; color: #1a6b3c; margin-top: 0.2rem; }

.explain-card {
    background: #f0faf4; border: 1px solid #a7d9b9; border-radius: 14px;
    padding: 1.2rem 1.4rem; color: #14532d; font-size: 0.97rem; line-height: 1.65;
}

.acc-badge {
    display: inline-block; background: #d1fae5; color: #065f46;
    border-radius: 999px; padding: 0.2rem 0.85rem;
    font-size: 0.85rem; font-weight: 600;
}

div.stButton > button {
    background: linear-gradient(135deg, #1a6b3c, #2d9e5f);
    color: white; border: none; border-radius: 10px;
    padding: 0.75rem 2.5rem; font-size: 1.05rem; font-weight: 600;
    width: 100%; cursor: pointer;
    box-shadow: 0 4px 15px rgba(26,107,60,0.3); transition: all 0.2s;
}
div.stButton > button:hover { filter: brightness(1.1); transform: translateY(-1px); }
.stSlider label { font-weight: 600; color: #374151; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load model ───────────────────────────────
@st.cache_resource(show_spinner="Training AI model...")
def cached_model():
    return get_model()

model, encoder, accuracy = cached_model()

# ── Session state defaults ───────────────────
for key, val in [
    ("auto_temp", None), ("auto_humidity", None),
    ("weather_city", ""), ("weather_desc", ""),
    ("weather_error", ""), ("last_result", None),
]:
    if key not in st.session_state:
        st.session_state[key] = val

# ── Hero ─────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <h1>🌾 Smart Crop Advisor</h1>
  <p>AI-powered precision agriculture &middot; Enter your soil data and location to get the perfect crop recommendation.</p>
  <span class="acc-badge">Model accuracy: {accuracy*100:.1f}%</span>
</div>
""", unsafe_allow_html=True)

col_in, col_out = st.columns([1.05, 0.95], gap="large")

# ══════════════════════════════════════════════
# LEFT COLUMN – Inputs
# ══════════════════════════════════════════════
with col_in:

    # ── Weather ───────────────────────────────
    st.markdown('<p class="section-title">🌍 Location-Based Weather (Auto-Fill)</p>', unsafe_allow_html=True)

    if OWM_API_KEY is None:
        st.info(
            "ℹ️ Weather auto-fill is disabled. "
            "Add **OWM_API_KEY** to `.streamlit/secrets.toml` (local) "
            "or Streamlit Cloud Secrets (deployed) to enable it.",
            icon="🔑",
        )
    else:
        city_col, btn_col = st.columns([3, 1.2])
        with city_col:
            city_input = st.text_input(
                "City / Location",
                placeholder="e.g. Chennai, Mumbai, Delhi...",
                label_visibility="collapsed",
                help="Enter your city to auto-fill temperature and humidity from live weather data.",
            )
        with btn_col:
            weather_btn = st.button("🌤 Get Weather", use_container_width=True)

        if weather_btn:
            st.session_state.weather_error = ""
            try:
                wx = fetch_weather(city_input)
                st.session_state.auto_temp     = wx["temperature"]
                st.session_state.auto_humidity = wx["humidity"]
                st.session_state.weather_city  = wx["city_name"]
                st.session_state.weather_desc  = wx["description"]
            except ValueError as e:
                st.session_state.weather_error = str(e)
                st.session_state.auto_temp     = None
                st.session_state.auto_humidity = None

        if st.session_state.weather_error:
            st.error(f"⚠️ {st.session_state.weather_error}")

        if st.session_state.auto_temp is not None:
            st.markdown(f"""
            <div class="weather-card">
              <div class="wc-city">📍 {st.session_state.weather_city} &middot; {st.session_state.weather_desc}</div>
              <div class="wc-vals">
                <div class="wc-item"><div class="wc-num">{st.session_state.auto_temp}&deg;C</div><div class="wc-label">Temperature</div></div>
                <div class="wc-item"><div class="wc-num">{st.session_state.auto_humidity}%</div><div class="wc-label">Humidity</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            st.caption("✅ Temperature & Humidity sliders pre-set to live values. Adjust manually if needed.")

    # Fallback city input if key not set (used in PDF report)
    city_input = st.session_state.get("weather_city", "")

    st.markdown("---")

    # ── Soil Nutrients ────────────────────────
    st.markdown('<p class="section-title">🧪 Soil Nutrient Levels</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: N = st.slider("Nitrogen (N)",   0,   140, 50, help="kg/ha")
    with c2: P = st.slider("Phosphorus (P)", 5,   145, 50, help="kg/ha")
    with c3: K = st.slider("Potassium (K)",  5,   205, 50, help="kg/ha")

    # ── Climate ───────────────────────────────
    st.markdown('<p class="section-title" style="margin-top:1.2rem">🌡️ Climate Conditions</p>', unsafe_allow_html=True)

    temp_default     = float(st.session_state.auto_temp)     if st.session_state.auto_temp     is not None else 25.0
    humidity_default = float(st.session_state.auto_humidity) if st.session_state.auto_humidity is not None else 65.0
    temp_default     = max(8.0,  min(44.0,  temp_default))
    humidity_default = max(14.0, min(100.0, humidity_default))

    c4, c5 = st.columns(2)
    with c4:
        temperature = st.slider("Temperature (°C)", 8.0, 44.0,  temp_default,     0.1, help="Auto-filled from weather if available")
        humidity    = st.slider("Humidity (%)",     14.0, 100.0, humidity_default, 0.1, help="Auto-filled from weather if available")
    with c5:
        ph       = st.slider("pH Value",       3.5,  9.9,   6.5,   0.01, help="3.5 = acidic, 9.9 = alkaline")
        rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, 100.0,  0.5,  help="Annual rainfall in mm")

    st.markdown("")
    predict_btn = st.button("🔍 Predict Best Crop", use_container_width=True)


# ══════════════════════════════════════════════
# RIGHT COLUMN – Results
# ══════════════════════════════════════════════
with col_out:
    st.markdown('<p class="section-title">📊 Recommendation</p>', unsafe_allow_html=True)

    if predict_btn:
        with st.spinner("Analysing your field data..."):
            crop = predict_crop(model, encoder, N, P, K, temperature, humidity, ph, rainfall)
            info = get_crop_recommendation(crop)

        st.session_state.last_result = {
            "city": st.session_state.weather_city or "",
            "N": N, "P": P, "K": K,
            "temperature": temperature, "humidity": humidity,
            "ph": ph, "rainfall": rainfall,
            "crop": crop, "info": info,
        }

    if st.session_state.last_result:
        r = st.session_state.last_result
        crop, info = r["crop"], r["info"]

        st.markdown(f"""
        <div class="result-main">
          <div class="crop-emoji">{info['emoji']}</div>
          <div class="crop-name">{crop.title()}</div>
          <div class="crop-sub">Recommended crop for your field</div>
        </div>
        """, unsafe_allow_html=True)

        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f"""
            <div class="info-card">
              <div class="ic-label">💰 Estimated Profit</div>
              <div class="ic-value">{info['profit']}</div>
            </div>""", unsafe_allow_html=True)
        with r2:
            st.markdown(f"""
            <div class="info-card">
              <div class="ic-label">📅 Best Growing Season</div>
              <div class="ic-value">{info['season']}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="explain-card">
          <strong>🤖 Why this crop?</strong><br><br>
          {info['why']}
        </div>
        """, unsafe_allow_html=True)

        with st.expander("📋 Your Input Summary", expanded=False):
            summary = pd.DataFrame({
                "Parameter": ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)",
                              "Temperature", "Humidity", "pH", "Rainfall"],
                "Value":     [r["N"], r["P"], r["K"],
                              f"{r['temperature']} C", f"{r['humidity']} %",
                              r["ph"], f"{r['rainfall']} mm"],
            })
            st.table(summary.set_index("Parameter"))

        # ── Download PDF ──────────────────────
        st.markdown("")
        pdf_bytes = generate_pdf_report(
            city        = r["city"],
            N=r["N"], P=r["P"], K=r["K"],
            temperature = r["temperature"],
            humidity    = r["humidity"],
            ph          = r["ph"],
            rainfall    = r["rainfall"],
            crop        = r["crop"],
            info        = r["info"],
            accuracy    = accuracy,
        )
        st.download_button(
            label               = "📄 Download Report as PDF",
            data                = pdf_bytes,
            file_name           = f"crop_recommendation_{crop.replace(' ','_')}.pdf",
            mime                = "application/pdf",
            use_container_width = True,
        )

    else:
        st.markdown("""
        <div style="background:#f7faf8;border:2px dashed #a7d9b9;border-radius:14px;
                    padding:3rem 2rem;text-align:center;color:#6b7280;">
          <div style="font-size:3.5rem;margin-bottom:0.8rem">🌿</div>
          <p style="font-size:1.05rem;font-weight:600;color:#374151">
            Set your soil & climate values on the left,<br>then click <em>Predict Best Crop</em>.
          </p>
          <p style="font-size:0.88rem;margin-top:0.5rem">
            Optionally enter your city above to auto-fill temperature &amp; humidity.<br>
            Our model was trained on <strong>2,200+ field records</strong> across 22 crops.
          </p>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style="text-align:center;color:#9ca3af;font-size:0.82rem">
  🌾 Smart Crop Advisor v2 &middot; Random Forest ML + OpenWeatherMap + PDF Reports &middot; Built with Python &amp; Streamlit
</p>
""", unsafe_allow_html=True)
