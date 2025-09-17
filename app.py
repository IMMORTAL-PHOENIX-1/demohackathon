# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pipeline import predict_fish_catch, predict_biodiversity, forecast_series

st.set_page_config(page_title="Unified Marine Data Platform", layout="wide")
st.sidebar.title("🌊 CMLRE Marine Platform")
page = st.sidebar.radio(
    "Navigate", 
    ["Home", "Fisheries Regression", "Biodiversity Classification", "Forecasting", "Integration"]
)

# ================= HOME ===================
if page == "Home":
    st.title("🌊 Unified Marine Data Platform (Prototype)")
    st.markdown("""
    **What this does:**  
    - 🎣 Predict fish catch from ocean & biodiversity inputs  
    - 🌱 Classify biodiversity health  
    - 📈 Forecast environmental trends  
    """)
    st.image("https://imgs.mongabay.com/wp-content/uploads/sites/20/2018/08/14172253/fis00525-1200x800.jpg",
             use_container_width=True)

# ================= REGRESSION ===================
elif page == "Fisheries Regression":
    st.title("🎣 Fisheries Regression")
    temp = st.slider("Avg Temperature (°C)", 5.0, 30.0, 16.5, step=0.1)
    sal = st.slider("Avg Salinity (PSU)", 30.0, 40.0, 35.0, step=0.1)
    species = st.number_input("Species Count (approx)", value=2000, min_value=0, step=1)
    dna = st.number_input("DNA Markers (count)", value=100, min_value=0, step=1)

    if st.button("Predict Fish Catch"):
        inp = {
            "Avg_Temperature(C)": temp,
            "Avg_Salinity(PSU)": sal,
            "Species_Count": species,
            "DNA_Markers": dna
        }
        try:
            pred = predict_fish_catch(inp)
            st.success(f"Predicted Fish Catch: {pred:,.0f} tons")

            # Show regression scatter (mock example)
            df = pd.read_csv("data/merged_dataset.csv")
            fig, ax = plt.subplots()
            sns.regplot(x=df["Avg_Temperature(C)"], y=df["Fish_Catch(tons)"], ax=ax, line_kws={"color":"red"})
            ax.set_title("Temperature vs Fish Catch")
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Prediction error: {e}")

# ================= CLASSIFICATION ===================
elif page == "Biodiversity Classification":
    st.title("🌱 Biodiversity Classification")
    temp = st.slider("Avg Temperature (°C)", 5.0, 30.0, 16.5, step=0.1)
    sal = st.slider("Avg Salinity (PSU)", 30.0, 40.0, 35.0, step=0.1)
    species = st.number_input("Species Count", value=2000, min_value=0, step=1)
    dna = st.number_input("DNA Markers", value=100, min_value=0, step=1)

    if st.button("Predict Biodiversity Status"):
        inp = {
            "Avg_Temperature(C)": temp,
            "Avg_Salinity(PSU)": sal,
            "Species_Count": species,
            "DNA_Markers": dna
        }
        try:
            label = predict_biodiversity(inp)
            st.success(f"Predicted Biodiversity Status: {label}")

            # Example: Distribution plot
            df = pd.read_csv("data/merged_dataset.csv")
            fig, ax = plt.subplots()
            sns.countplot(x="Biodiversity_Status", data=df, palette="viridis", ax=ax)
            ax.set_title("Biodiversity Status Distribution")
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Prediction error: {e}")

# ================= FORECASTING ===================
elif page == "Forecasting":
    st.title("📈 Forecasting Trends")
    var = st.selectbox("Select variable to forecast", options=["Avg_Temperature(C)", "Avg_Salinity(PSU)", "Fish_Catch(tons)"])
    region = st.selectbox("Region (optional)", options=[None, "Pacific", "Atlantic", "Indian"])
    if st.button("Run Forecast"):
        with st.spinner("Running forecast (Prophet) ..."):
            try:
                fc = forecast_series(var_name=var, region=region, periods=10)
                st.write("Forecast (next 10):")
                st.dataframe(fc[["ds", "yhat"]].tail(10))

                fig, ax = plt.subplots()
                ax.plot(fc["ds"], fc["yhat"], label="Forecast")
                ax.fill_between(fc["ds"], fc["yhat_lower"], fc["yhat_upper"], alpha=0.2, color="skyblue")
                ax.set_title(f"Forecast for {var}")
                plt.xticks(rotation=30)
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Forecast error: {e}")

# ================= INTEGRATION ===================
elif page == "Integration":
    st.title("🔗 Integration (one-shot)")
    temp = st.slider("Avg Temperature (°C)", 5.0, 30.0, 16.5, step=0.1)
    sal = st.slider("Avg Salinity (PSU)", 30.0, 40.0, 35.0, step=0.1)
    species = st.number_input("Species Count", value=2000, min_value=0, step=1)
    dna = st.number_input("DNA Markers", value=100, min_value=0, step=1)

    if st.button("Run Unified Pipeline"):
        inp = {
            "Avg_Temperature(C)": temp,
            "Avg_Salinity(PSU)": sal,
            "Species_Count": species,
            "DNA_Markers": dna
        }
        try:
            catch = predict_fish_catch(inp)
            status = predict_biodiversity(inp)
            st.success(f"🎣 Fish Catch: {catch:,.0f} tons")
            st.success(f"🌱 Biodiversity Status: {status}")

            # Show combined visual
            df = pd.read_csv("data/merged_dataset.csv")
            fig, ax = plt.subplots()
            sns.scatterplot(data=df, x="Species_Count", y="Fish_Catch(tons)", hue="Biodiversity_Status", ax=ax)
            ax.set_title("Unified View: Species vs Fish Catch")
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Pipeline error: {e}")
