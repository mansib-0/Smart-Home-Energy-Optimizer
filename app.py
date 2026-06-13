import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart Home Energy Optimizer", page_icon="⚡", layout="wide")

st.title("⚡ Smart Home Energy Optimizer")
st.write("Predict your future electricity usage and receive AI-driven recommendations to reduce your carbon footprint and save money.")

@st.cache_resource
def train_energy_model():
    # Synthetic Time Series data for household energy consumption
    np.random.seed(42)
    days = 365
    
    # Features: Day of year, Temperature, Is_Weekend, HVAC_Usage_Hours
    day_of_year = np.arange(1, days + 1)
    # Simulate seasonal temperature (Cold in winter, hot in summer)
    temperature = 15 - 10 * np.cos(2 * np.pi * day_of_year / 365) + np.random.normal(0, 3, days)
    is_weekend = np.array([1 if d % 7 >= 5 else 0 for d in day_of_year])
    hvac_hours = np.clip(np.abs(temperature - 20) * 0.8 + np.random.normal(0, 1, days), 0, 24)
    
    # Target: kW/h consumed
    # Base load + HVAC load + weekend spike
    energy_kwh = 10 + (hvac_hours * 2.5) + (is_weekend * 5) + np.random.normal(0, 2, days)
    
    df = pd.DataFrame({
        'Day': day_of_year,
        'Temp': temperature,
        'Weekend': is_weekend,
        'HVAC': hvac_hours,
        'Energy': energy_kwh
    })
    
    X = df[['Day', 'Temp', 'Weekend', 'HVAC']]
    y = df['Energy']
    
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, df

with st.spinner("Training predictive models on historical data..."):
    model, historical_df = train_energy_model()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Forecast Next 7 Days")
    current_day = st.slider("Select Current Day of Year", 1, 358, 180)
    
    if st.button("Generate Forecast & Insights"):
        with st.spinner("Calculating..."):
            future_days = np.arange(current_day, current_day + 7)
            # Simulated future weather
            future_temp = 15 - 10 * np.cos(2 * np.pi * future_days / 365)
            future_weekend = np.array([1 if d % 7 >= 5 else 0 for d in future_days])
            
            # What happens if they don't change behavior
            future_hvac_base = np.clip(np.abs(future_temp - 20) * 0.8, 0, 24)
            X_future = pd.DataFrame({
                'Day': future_days,
                'Temp': future_temp,
                'Weekend': future_weekend,
                'HVAC': future_hvac_base
            })
            
            base_prediction = model.predict(X_future)
            total_expected_kwh = np.sum(base_prediction)
            
            # Optimization scenario: Turn HVAC off for 2 hours a day
            X_optimized = X_future.copy()
            X_optimized['HVAC'] = np.clip(X_future['HVAC'] - 2, 0, 24)
            optimized_prediction = model.predict(X_optimized)
            total_optimized_kwh = np.sum(optimized_prediction)
            
            st.success("Forecast Complete")
            st.metric(label="Expected 7-Day Usage", value=f"{total_expected_kwh:.1f} kWh")
            
            savings = total_expected_kwh - total_optimized_kwh
            money_saved = savings * 0.15 # Assume $0.15 per kWh
            
            st.info(f"💡 **AI Suggestion:** Reducing daily HVAC usage by just 2 hours will save you **{savings:.1f} kWh** (${money_saved:.2f}) this week!")

with col2:
    st.subheader("Historical vs Predicted Usage")
    # Plot historical data (last 30 days) and prediction
    fig, ax = plt.subplots(figsize=(10, 4))
    
    past_days_mask = (historical_df['Day'] >= current_day - 30) & (historical_df['Day'] < current_day)
    past_data = historical_df[past_days_mask]
    
    ax.plot(past_data['Day'], past_data['Energy'], label='Historical Usage', color='gray')
    
    if 'future_days' in locals():
        ax.plot(future_days, base_prediction, label='Expected Usage (No Change)', color='red', linestyle='--')
        ax.plot(future_days, optimized_prediction, label='Optimized Usage (AI Plan)', color='green', marker='o')
        
    ax.set_xlabel('Day of Year')
    ax.set_ylabel('Energy Consumed (kWh)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    st.pyplot(fig)

st.markdown("---")
st.markdown("*Built using Scikit-Learn (Gradient Boosting Regressor) & Streamlit.*")
