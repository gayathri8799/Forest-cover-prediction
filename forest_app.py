import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("rf_top15_final_model.pkl")

# Map numeric labels to forest cover type names (customize if needed)
cover_type_mapping = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz"
}

# -----------------------------
# Streamlit App
# -----------------------------
st.title("🌿 EcoType: Forest Cover Type Prediction")
st.write("Enter values for the top 15 features to predict forest cover type.")

# -----------------------------
# User Inputs
# -----------------------------
def user_input_features():
    Elevation = st.number_input("Elevation (meters)", value=3000)
    Horizontal_Distance_To_Roadways = st.number_input("Horizontal Distance to Roadways (m)", value=500)
    Horizontal_Distance_To_Fire_Points = st.number_input("Horizontal Distance to Fire Points (m)", value=1000)
    Hydro_Road_Ratio = st.number_input("Hydrology/Road Ratio", value=1.0)
    Hydro_Elev_Diff = st.number_input("Hydrology Elevation Difference", value=0)
    Wilderness_Area_1 = st.selectbox("Wilderness Area 1 (0 or 1)", [0,1])
    Total_Hydrology_Distance = st.number_input("Total Hydrology Distance", value=500)
    Horizontal_Distance_To_Hydrology = st.number_input("Horizontal Distance to Hydrology", value=300)
    Vertical_Distance_To_Hydrology = st.number_input("Vertical Distance to Hydrology", value=10)
    Aspect = st.number_input("Aspect (degrees)", value=45)
    Slope_Elev_Interaction = st.number_input("Slope × Elevation Interaction", value=10000)
    Total_Hillshade = st.number_input("Total Hillshade", value=200)
    Hillshade_Diff_Morn_Eve = st.number_input("Morning vs Evening Hillshade Difference", value=0)
    Hillshade_Noon = st.number_input("Hillshade at Noon", value=150)
    Hillshade_9am = st.number_input("Hillshade at 9AM", value=50)
    
    data = {
        "Elevation": Elevation,
        "Horizontal_Distance_To_Roadways": Horizontal_Distance_To_Roadways,
        "Horizontal_Distance_To_Fire_Points": Horizontal_Distance_To_Fire_Points,
        "Hydro_Road_Ratio": Hydro_Road_Ratio,
        "Hydro_Elev_Diff": Hydro_Elev_Diff,
        "Wilderness_Area_1": Wilderness_Area_1,
        "Total_Hydrology_Distance": Total_Hydrology_Distance,
        "Horizontal_Distance_To_Hydrology": Horizontal_Distance_To_Hydrology,
        "Vertical_Distance_To_Hydrology": Vertical_Distance_To_Hydrology,
        "Aspect": Aspect,
        "Slope_Elev_Interaction": Slope_Elev_Interaction,
        "Total_Hillshade": Total_Hillshade,
        "Hillshade_Diff_Morn_Eve": Hillshade_Diff_Morn_Eve,
        "Hillshade_Noon": Hillshade_Noon,
        "Hillshade_9am": Hillshade_9am
    }
    
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Forest Cover Type"):
    prediction_numeric = model.predict(input_df)[0]
    prediction_name = cover_type_mapping.get(prediction_numeric, "Unknown")
    prediction_proba = model.predict_proba(input_df)

    st.subheader("🌳 Predicted Cover Type")
    st.write(f"**{prediction_name}**")

    # Ensure classes are integers
model_classes = [int(c) for c in model.classes_]

# Map numeric classes to cover type names
proba_df = pd.DataFrame(
    prediction_proba, 
    columns=[cover_type_mapping.get(c, f"Class_{c}") for c in model_classes]
)

# Transpose for better display
st.dataframe(proba_df.T.rename(columns={0:"Probability"}))