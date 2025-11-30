import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model_path = 'house_price_model.pkl'
try:
    model = joblib.load(model_path)
except FileNotFoundError:
    st.error("Model file not found. Please run train_model.py first.")
    st.stop()

st.title("House Price Prediction App")
st.write("Enter the details of the house to get a price prediction.")

# Input fields
area = st.number_input("Area (sq ft)", min_value=0)
bedrooms = st.number_input("Bedrooms", min_value=0, step=1)
bathrooms = st.number_input("Bathrooms", min_value=0, step=1)
floors = st.number_input("Floors", min_value=0, step=1)
year_built = st.number_input("Year Built", min_value=1800, max_value=2025, step=1)

# Categorical inputs (You might need to know the unique values from the dataset to populate these correctly)
# For now, I'll use text input or selectbox if I knew the options. 
# Since I don't have the unique values handy in this context without running the script, 
# I will assume some common values or read them if possible.
# Better approach: Load the dataset to get unique values for dropdowns.

data_path = 'House Price Prediction Dataset.csv'
try:
    df = pd.read_csv(data_path)
    locations = df['Location'].unique()
    conditions = df['Condition'].unique()
    garages = df['Garage'].unique()
except FileNotFoundError:
    st.error("Dataset not found. Cannot populate dropdowns.")
    st.stop()

location = st.selectbox("Location", locations)
condition = st.selectbox("Condition", conditions)
garage = st.selectbox("Garage", garages)

# Create a dataframe for the input
input_data = pd.DataFrame({
    'Area': [area],
    'Bedrooms': [bedrooms],
    'Bathrooms': [bathrooms],
    'Floors': [floors],
    'YearBuilt': [year_built],
    'Location': [location],
    'Condition': [condition],
    'Garage': [garage]
})

if st.button("Predict Price"):
    try:
        prediction = model.predict(input_data)
        st.success(f"The predicted price is: ${prediction[0]:,.2f}")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
