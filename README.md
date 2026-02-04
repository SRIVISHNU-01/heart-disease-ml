# Heart Disease Predictor 💓

**Simple Streamlit web app** that predicts the likelihood of heart disease using a trained Random Forest model. The project includes training code, a dataset, and a Streamlit app for interactive predictions and model metrics visualization.

---

## 🔧 Prerequisites

- **OS:** Windows (instructions below use Windows commands)
- **Python:** 3.8+ recommended
- Recommended: use a virtual environment

---

## ⚙️ Setup

1. Open a terminal in the project folder (where `app.py` and `train_model.py` live).

2. Create and activate a virtual environment (Windows):

```powershell
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

---

## 🏋️ Train the model (optional)

If you want to retrain the model from the CSV dataset (or if `heart_model.pkl` / `scaler.pkl` are missing):

```powershell
python train_model.py
```

This script will:
- Read `heart.csv` dataset
- Train a Random Forest model
- Save `heart_model.pkl` and `scaler.pkl` to the project root

> Note: `heart_model.pkl` and `scaler.pkl` are already included in the repo, so you can run the app immediately.

---

## ▶️ Run the Streamlit app

Start the app with Streamlit for the best output:

```powershell
streamlit run app.py
```

Or (less recommended) you can run directly with:

```powershell
python app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`) to view the web UI.

---

## 🧭 How to use

- Use the **sidebar** to enter health data (age, sex, chest pain type, blood pressure, cholesterol, etc.).
- Click **Predict** to get a prediction:
  - ✅ "You are unlikely to have heart disease." (no disease)
  - ❌ "You may be at risk of heart disease." (possible disease)
- The app also shows model **accuracy**, **classification report**, **confusion matrix**, and **data visualizations**.

---

## Project files

- `app.py` — Streamlit app (front-end + metrics)
- `train_model.py` — training script (trains RandomForest and saves model + scaler)
- `heart.csv` — dataset used for training and visuals
- `heart_model.pkl` — trained model (pickle)
- `scaler.pkl` — feature scaler (pickle)
- `samples/` — example or sample inputs (if any)

---

## Troubleshooting ❗

- If `streamlit` command is not found, ensure your virtualenv is active and packages are installed.
- If the app fails because `heart_model.pkl` or `scaler.pkl` are missing, run `python train_model.py` to regenerate them.

---

## 💡 Tips

- To update the model, modify `train_model.py` (e.g., change model type or hyperparameters), then re-run it to create new `.pkl` files.
- Save any additional artifacts (plots, model weights) into a `models/` or `artifacts/` folder for organization.

---

If you want, I can also add a small CLI or GitHub Actions workflow to automate training and deployment. ✅