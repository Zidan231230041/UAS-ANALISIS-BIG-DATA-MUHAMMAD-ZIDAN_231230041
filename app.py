import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Risiko Resign Karyawan (IBM HR)",
    page_icon="📊",
    layout="wide"
)

# Load data & model
@st.cache_data
def load_data():
    return pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

@st.cache_resource
def load_artifacts():
    model = joblib.load("model_rf.pkl")
    scaler = joblib.load("scaler.pkl")
    encoders = joblib.load("label_encoders.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return model, scaler, encoders, feature_cols

df = load_data()
model_rf, scaler, label_encoders, feature_cols = load_artifacts()

# Header utama
st.title("📊 Dashboard Analisis & Prediksi Risiko Resign Karyawan")
st.markdown(
    "Aplikasi interaktif berbasis **Random Forest** untuk memvisualisasikan dataset "
    "**IBM HR Analytics Employee Attrition** dan melakukan simulasi prediksi risiko pengunduran diri karyawan."
)

# Sidebar navigasi
menu = st.sidebar.radio(
    "Navigasi Menu",
    ["Ringkasan & Visualisasi Data", "Evaluasi Model & Faktor Utama", "Simulasi Prediksi Karyawan"]
)

# ==========================================
# MENU 1: RINGKASAN & VISUALISASI DATA
# ==========================================
if menu == "Ringkasan & Visualisasi Data":
    st.subheader("Ringkasan Dataset")
    total_emp = len(df)
    resign_count = (df["Attrition"] == "Yes").sum()
    stay_count = (df["Attrition"] == "No").sum()
    resign_rate = resign_count / total_emp * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Karyawan", f"{total_emp:,}")
    col2.metric("Bertahan (No)", f"{stay_count:,}")
    col3.metric("Resign (Yes)", f"{resign_count:,}")
    col4.metric("Tingkat Resign", f"{resign_rate:.2f}%")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Distribusi Status Attrition")
        fig1, ax1 = plt.subplots(figsize=(5, 3.5))
        sns.countplot(data=df, x="Attrition", palette=["#2ecc71", "#e74c3c"], ax=ax1)
        ax1.set_xlabel("Status Attrition")
        ax1.set_ylabel("Jumlah Karyawan")
        st.pyplot(fig1)

    with c2:
        st.markdown("#### Pengaruh Lembur (OverTime) terhadap Resign")
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        sns.countplot(data=df, x="OverTime", hue="Attrition", palette=["#2ecc71", "#e74c3c"], ax=ax2)
        ax2.set_xlabel("Lembur (OverTime)")
        ax2.set_ylabel("Jumlah Karyawan")
        st.pyplot(fig2)

    st.markdown("#### Contoh Data Karyawan")
    st.dataframe(df.head(15), use_container_width=True)

# ==========================================
# MENU 2: EVALUASI MODEL & FAKTOR UTAMA
# ==========================================
elif menu == "Evaluasi Model & Faktor Utama":
    st.subheader("Perbandingan Performa Model")
    df_eval = pd.DataFrame({
        "Model": ["Decision Tree", "Random Forest"],
        "Accuracy (%)": [84.35, 84.69],
        "Precision (%)": [52.94, 60.00],
        "Recall (%)": [19.15, 12.77],
        "F1-Score (%)": [28.12, 21.05],
        "ROC-AUC (%)": [66.65, 79.06]
    })
    st.dataframe(df_eval, use_container_width=True)
    st.info(
        "Model **Random Forest** dipilih sebagai model utama pada dashboard ini karena unggul pada "
        "**Accuracy (84,69%)**, **Precision (60,00%)**, dan **ROC-AUC (79,06%)** dibandingkan Decision Tree."
    )

    st.markdown("#### Top 10 Faktor Utama Penyebab Resign (Random Forest)")
    importances = pd.Series(model_rf.feature_importances_, index=feature_cols).sort_values(ascending=False).head(10)
    fig3, ax3 = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=importances.values, y=importances.index, palette="viridis", ax=ax3)
    ax3.set_xlabel("Tingkat Kepentingan (Feature Importance)")
    ax3.set_ylabel("Fitur")
    st.pyplot(fig3)

# ==========================================
# MENU 3: SIMULASI PREDIKSI KARYAWAN
# ==========================================
elif menu == "Simulasi Prediksi Karyawan":
    st.subheader("Simulasi Prediksi Risiko Resign Karyawan")
    st.write("Masukkan profil karyawan di bawah ini untuk memprediksi potensi pengunduran diri menggunakan model **Random Forest**.")

    with st.form("form_prediksi"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Usia (Age)", 18, 60, 30)
            monthly_income = st.number_input("Gaji Bulanan (MonthlyIncome)", 1000, 20000, 5000, step=100)
            distance = st.slider("Jarak Rumah ke Kantor (km)", 1, 30, 5)
            overtime = st.selectbox("Lembur (OverTime)", ["No", "Yes"])

        with col2:
            total_working_years = st.slider("Total Pengalaman Kerja (Tahun)", 0, 40, 6)
            years_at_company = st.slider("Masa Kerja di Perusahaan (Tahun)", 0, 40, 4)
            job_satisfaction = st.selectbox("Kepuasan Kerja (1-4)", [1, 2, 3, 4], index=2)
            department = st.selectbox("Departemen", sorted(df["Department"].unique()))

        with col3:
            job_role = st.selectbox("Jabatan (JobRole)", sorted(df["JobRole"].unique()))
            marital_status = st.selectbox("Status Pernikahan", sorted(df["MaritalStatus"].unique()))
            business_travel = st.selectbox("Frekuensi Perjalanan Dinas", sorted(df["BusinessTravel"].unique()))
            work_life_balance = st.selectbox("Work-Life Balance (1-4)", [1, 2, 3, 4], index=2)

        submitted = st.form_submit_button("🔍 Prediksi Risiko Resign")

    if submitted:
        # Gunakan nilai default (median/modus) untuk fitur lain yang tidak ada di form
        input_data = {}
        for col in feature_cols:
            if col in df.columns:
                if df[col].dtype == "object":
                    input_data[col] = df[col].mode()[0]
            else:
                    input_data[col] = float(df[col].median()) if pd.api.types.is_numeric_dtype(df[col]) else (int(label_encoders[col].transform([str(df[col].mode()[0])])[0]) if col in label_encoders else 0)
        # Timpa dengan input dari pengguna
        input_data["Age"] = age
        input_data["MonthlyIncome"] = monthly_income
        input_data["DistanceFromHome"] = distance
        input_data["OverTime"] = overtime
        input_data["TotalWorkingYears"] = total_working_years
        input_data["YearsAtCompany"] = years_at_company
        input_data["JobSatisfaction"] = job_satisfaction
        input_data["Department"] = department
        input_data["JobRole"] = job_role
        input_data["MaritalStatus"] = marital_status
        input_data["BusinessTravel"] = business_travel
        input_data["WorkLifeBalance"] = work_life_balance

        input_df = pd.DataFrame([{col: input_data[col] if col in input_data else (float(df[col].median()) if (col in df.columns and pd.api.types.is_numeric_dtype(df[col])) else (int(label_encoders[col].transform([str(df[col].mode()[0])])[0]) if (col in df.columns and col in label_encoders) else 0)) for col in feature_cols}])

        # Encoding kategorikal
        for col, le in label_encoders.items():
            if col in input_df.columns:
                input_df[col] = le.transform(input_df[col])

        # Normalisasi menggunakan scaler dari Colab
        input_scaled = scaler.transform(input_df)

        # Prediksi
        pred = model_rf.predict(input_scaled)[0]
        prob_resign = model_rf.predict_proba(input_scaled)[0][1] * 100

        st.markdown("---")
        st.subheader("Hasil Prediksi")
        if pred == 1 or prob_resign >= 50:
            st.error(f"⚠️ **Berisiko Resign** — Probabilitas Resign: **{prob_resign:.2f}%**")
        else:
            st.success(f"✅ **Cenderung Bertahan** — Probabilitas Resign: **{prob_resign:.2f}%**")
        st.progress(int(prob_resign))
