import streamlit as st
import pandas as pd
import pickle
import os
import plotly.graph_objects as go

# ✅ Auto-train if pickle files are missing
if not all(os.path.exists(f) for f in [
    "model_co2.pkl", "model_water.pkl", "model_waste.pkl",
    "le_material.pkl", "le_stage.pkl"
]):
    import train_model  # this will generate all .pkl files

# Load models and encoders
model_co2 = pickle.load(open("model_co2.pkl", "rb"))
model_water = pickle.load(open("model_water.pkl", "rb"))
model_waste = pickle.load(open("model_waste.pkl", "rb"))
le_material = pickle.load(open("le_material.pkl", "rb"))
le_stage = pickle.load(open("le_stage.pkl", "rb"))

# Load dataset
df = pd.read_csv("lca_data.csv")

# App title
st.title("🌍 AI-Driven LCA Tool for Mining & Metallurgy")
st.markdown("Estimate environmental footprint and simulate sustainable scenarios.")

# User Inputs
material = st.selectbox("Select Material", df['Material'].unique())
stage = st.selectbox("Select Stage", df['Stage'].unique())
energy_mj = st.slider("Energy Used (MJ per ton)", 1000, 15000, 5000)
production_qty = st.number_input("Production Quantity (tons)", min_value=1, value=1000)

# Encode inputs
material_enc = le_material.transform([material])[0]
stage_enc = le_stage.transform([stage])[0]
X_input = [[material_enc, stage_enc, energy_mj]]

# Predict LCA values
co2_per_ton = model_co2.predict(X_input)[0]
water_per_ton = model_water.predict(X_input)[0]
waste_per_ton = model_waste.predict(X_input)[0]

# Scale to production quantity
total_co2 = co2_per_ton * production_qty
total_water = water_per_ton * production_qty
total_waste = waste_per_ton * production_qty

# Display results
st.subheader("📊 LCA Results")
st.write(f"**CO₂ per ton:** {co2_per_ton:.2f} kg")
st.write(f"**Water per ton:** {water_per_ton:.2f} L")
st.write(f"**Waste per ton:** {waste_per_ton:.2f} kg")
st.write(f"**Total CO₂:** {total_co2:.2f} kg")
st.write(f"**Total Water:** {total_water:.2f} L")
st.write(f"**Total Waste:** {total_waste:.2f} kg")

# Sankey Diagram
st.subheader("🔗 Material Flow Sankey Diagram")
labels = ["Material Input", "Energy Use", "CO₂ Emission", "Water Footprint", "Waste"]
values = [production_qty, energy_mj*production_qty/100, total_co2, total_water, total_waste]

fig = go.Figure(data=[go.Sankey(
    node=dict(pad=15, thickness=20, line=dict(color="black", width=0.5), label=labels),
    link=dict(source=[0,0,0,0], target=[1,2,3,4], value=values)
)])
st.plotly_chart(fig)

# Scenario Simulation
st.subheader("⚡ Scenario Simulation")
renewable_percent = st.slider("Renewable Energy %", 0, 100, 0)
adjusted_energy = energy_mj * (1 - renewable_percent/100)
X_input_scenario = [[material_enc, stage_enc, adjusted_energy]]
co2_scenario = model_co2.predict(X_input_scenario)[0]*production_qty

st.write(f"**Total CO₂ after {renewable_percent}% renewable energy:** {co2_scenario:.2f} kg")
st.success(f"CO₂ reduced by {total_co2 - co2_scenario:.2f} kg!")
