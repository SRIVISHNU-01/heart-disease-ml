import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Page config
st.set_page_config(page_title="Heart Disease Predictor", layout="wide")

# Load model and scaler
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load data for visuals
df = pd.read_csv("heart.csv")
X = df.drop("target", axis=1)
y = df["target"]

# Sidebar - User Input
st.sidebar.header("User Health Information")
age = st.sidebar.slider('Age', 18, 100, 45)
sex = st.sidebar.radio('Sex (1=Male, 0=Female)', [1, 0])
cp = st.sidebar.selectbox('Chest Pain Type (cp)', [0, 1, 2, 3])
trestbps = st.sidebar.slider('Resting Blood Pressure', 80, 200, 120)
chol = st.sidebar.slider('Cholesterol (mg/dL)', 100, 400, 200)
fbs = st.sidebar.radio('Fasting Blood Sugar > 120 (1=Yes, 0=No)', [1, 0])
restecg = st.sidebar.selectbox('Resting ECG', [0, 1, 2])
thalach = st.sidebar.slider('Max Heart Rate', 60, 220, 150)
exang = st.sidebar.radio('Exercise Induced Angina (1=Yes, 0=No)', [1, 0])
oldpeak = st.sidebar.slider('ST Depression (oldpeak)', 0.0, 6.0, 1.0, step=0.1)
slope = st.sidebar.selectbox('Slope of Peak Exercise ST', [0, 1, 2])
ca = st.sidebar.selectbox('Number of Major Vessels (ca)', [0, 1, 2, 3])
thal = st.sidebar.selectbox('Thalassemia (thal)', [0, 1, 2])

input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                        thalach, exang, oldpeak, slope, ca, thal]])
input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)

# Prediction Display
st.title("💓 Heart Disease Prediction Web App")
st.write("This app uses a trained machine learning model to predict your heart disease risk.")

if st.button("Predict"):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
       st.error("❌ Prediction: You may be at risk of heart disease. Please consult a doctor.")
    else:
       st.success("✅ Prediction: You are unlikely to have heart disease.")

# Accuracy Evaluation (using data already used in training script)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

X_scaled = scaler.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, output_dict=True)

st.subheader("📊 Model Accuracy and Metrics")
st.write(f"**Accuracy:** {acc:.2f}")
st.dataframe(pd.DataFrame(class_report).transpose())

# Confusion Matrix
fig1, ax1 = plt.subplots()
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='coolwarm', xticklabels=["No Disease", "Disease"], yticklabels=["No Disease", "Disease"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig1)

# Pie Chart for Target Distribution
st.subheader("🧬 Data Overview")
labels = ["No Disease", "Disease"]
target_counts = df["target"].value_counts()
fig2, ax2 = plt.subplots()
ax2.pie(target_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=["#90ee90", "#ff9999"])
ax2.axis('equal')
st.pyplot(fig2)

# Histogram of a selected feature
if st.checkbox("Show Feature Distribution"):
    selected_feat = st.selectbox("Choose Feature", X.columns)
    fig3, ax3 = plt.subplots()
    sns.histplot(df[selected_feat], kde=True, ax=ax3, color='skyblue')
    st.pyplot(fig3)
