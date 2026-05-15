# 🌾 AI-Based Smart Agriculture Crop Recommendation System

An end-to-end machine learning application that recommends the most suitable crop
for a given field based on soil nutrients and climate conditions.

> **Security note:** API keys are loaded via `st.secrets` — never hardcoded.
> Safe for public GitHub repositories.

---

## 📁 Project Structure

```
smart_crop_project/
├── app.py                          # Main Streamlit application
├── crop_model.pkl                  # Pre-trained Random Forest model
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── .gitignore                      # Excludes secrets.toml & junk files
│
├── .streamlit/
│   └── secrets.toml                # 🔐 LOCAL ONLY — never commit this!
│
├── Crop_recommendation.csv         # Dataset 1
├── Crop_recommendation__1_.csv     # Dataset 2
└── Crop_Recommendation__2_.csv     # Dataset 3
```

---

## 🚀 Quick Start (Local Development)

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/smart_crop_project.git
cd smart_crop_project
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your OpenWeatherMap API key
Create the file `.streamlit/secrets.toml` (it already exists in the repo as a template):
```toml
OWM_API_KEY = "your_actual_api_key_here"
```
Get a free key at https://openweathermap.org/api

### 5. Run the app
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ☁️ Deploying to Streamlit Cloud

### Step 1 — Push to GitHub
```bash
git add .
git commit -m "Initial commit"
git push origin main
```
> `secrets.toml` is excluded by `.gitignore` — your API key stays private.

### Step 2 — Connect Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click **"New app"**
3. Select your GitHub repository and branch
4. Set **Main file path** → `app.py`
5. Click **"Deploy!"**

### Step 3 — Add your API key in Streamlit Cloud
> This is the critical step — **never put secrets in GitHub**.

1. In your deployed app dashboard, click **⋮ (three dots)** → **"Settings"**
2. Select the **"Secrets"** tab
3. Paste the following:
   ```toml
   OWM_API_KEY = "your_actual_api_key_here"
   ```
4. Click **"Save"** — the app will automatically restart.

---

## 🔐 Security Architecture

| Location | How the key is stored | Safe for GitHub? |
|---|---|---|
| Local dev | `.streamlit/secrets.toml` (gitignored) | ✅ Yes |
| Streamlit Cloud | App Settings → Secrets tab | ✅ Yes |
| `app.py` source code | **Never** — loaded via `st.secrets` | ✅ Yes |

The app gracefully disables the weather feature if no key is found,
so the crop prediction system works fully even without weather integration.

---

## 🏗️ Architecture

| Section | Description |
|---|---|
| **1 – Data Preprocessing** | Load 3 CSVs, standardise columns, merge, deduplicate |
| **2 – Model Training** | Random Forest (200 trees) · 80/20 split · joblib cache |
| **3 – Prediction Engine** | 7 numeric inputs → predicted crop label |
| **4 – Recommendation Layer** | Knowledge-base: profit, season, explanation for 22 crops |
| **5 – Weather API** | OpenWeatherMap live auto-fill for temperature & humidity |
| **6 – PDF Reports** | ReportLab download with full recommendation summary |
| **7 – Streamlit UI** | Sliders, weather card, result cards, gradient styling |

---

## 🌡️ Input Parameters

| Parameter | Range | Unit |
|---|---|---|
| Nitrogen (N) | 0 – 140 | kg/ha |
| Phosphorus (P) | 5 – 145 | kg/ha |
| Potassium (K) | 5 – 205 | kg/ha |
| Temperature | 8 – 44 | °C |
| Humidity | 14 – 100 | % |
| pH Value | 3.5 – 9.9 | — |
| Rainfall | 20 – 300 | mm |

---

## 🌾 Supported Crops (22)

Rice · Maize · Chickpea · Kidney Beans · Pigeon Peas · Moth Beans · Mung Bean ·
Black Gram · Lentil · Pomegranate · Banana · Mango · Grapes · Watermelon ·
Muskmelon · Apple · Orange · Papaya · Coconut · Cotton · Jute · Coffee

---

## 📊 Model Performance

- **Algorithm**: Random Forest Classifier (200 estimators)
- **Dataset**: 2,926 unique records after merge & deduplication
- **Test Accuracy**: ~99.8% on held-out 20% split

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **ML**: Scikit-learn (Random Forest), Joblib
- **Data**: Pandas, NumPy
- **Weather**: OpenWeatherMap REST API
- **PDF**: ReportLab
