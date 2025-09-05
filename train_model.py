import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load dataset
df = pd.read_csv("lca_data.csv")

# Encode categorical variables
le_material = LabelEncoder()
le_stage = LabelEncoder()
df['Material_enc'] = le_material.fit_transform(df['Material'])
df['Stage_enc'] = le_stage.fit_transform(df['Stage'])

# Features and targets
X = df[['Material_enc', 'Stage_enc', 'Energy_MJ_per_ton']]
y_co2 = df['CO2_kg_per_ton']
y_water = df['Water_L_per_ton']
y_waste = df['Waste_kg_per_ton']

# Train models
model_co2 = RandomForestRegressor(n_estimators=100, random_state=42)
model_co2.fit(X, y_co2)

model_water = RandomForestRegressor(n_estimators=100, random_state=42)
model_water.fit(X, y_water)

model_waste = RandomForestRegressor(n_estimators=100, random_state=42)
model_waste.fit(X, y_waste)

# Save models and encoders
pickle.dump(model_co2, open("model_co2.pkl", "wb"))
pickle.dump(model_water, open("model_water.pkl", "wb"))
pickle.dump(model_waste, open("model_waste.pkl", "wb"))
pickle.dump(le_material, open("le_material.pkl", "wb"))
pickle.dump(le_stage, open("le_stage.pkl", "wb"))

print("✅ Models and encoders saved successfully!")
