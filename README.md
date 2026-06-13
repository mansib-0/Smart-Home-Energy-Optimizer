# Smart Home Energy Optimizer

An intelligent dashboard that predicts household energy consumption and provides actionable recommendations to reduce costs and carbon footprint.

## Features
- **Predictive Modeling:** Uses a `GradientBoostingRegressor` from Scikit-Learn to forecast electricity usage (kWh) based on historical patterns, weather (temperature), and day of the week.
- **Scenario Optimization:** Automatically simulates usage scenarios (e.g., reducing HVAC running time) to show projected cost and energy savings.
- **Data Visualization:** Employs `Matplotlib` to chart historical usage against the AI's standard forecast and optimized forecast.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mansib-0/Smart-Home-Energy-Optimizer.git
cd Smart-Home-Energy-Optimizer
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Start the web application:
```bash
streamlit run app.py
```
*(Note: This application generates synthetic historical data for demonstration purposes. In a real smart home environment, the model would be fed via APIs from smart meters or IoT devices.)*
