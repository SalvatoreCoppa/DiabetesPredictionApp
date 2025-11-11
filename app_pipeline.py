import streamlit as st
import joblib
import pandas as pd
from PIL import Image

# Load the model and scaler
@st.cache_resource
def load(transformer_path, model_path):
    transformer = joblib.load(transformer_path)
    model = joblib.load(model_path)
    return transformer, model

# Make predictions
def inference(subject_data, transformer, model, feat_cols):
    df = pd.DataFrame([subject_data], columns = feat_cols)
    tr = transformer.fit(df)
    X = tr.transform(df)
    features = pd.DataFrame(X, columns = feat_cols)
    if (model.predict(features) == 0):
        result = "This is a healthy person!"
    else:
        result = "This person has high chances of having diabetics!"
    # Save result to a log file
    with open('logs/diabetes_prediction_rf_pipeline.log', 'a') as f:
        f.write(result + '\n')
    return result

# Sidebar
st.title('Diabetes Prediction App')
st.write('The data for the following example is originally from the National Institute of Diabetes and Digestive and Kidney Diseases and contains information on females at least 21 years old of Pima Indian heritage. This is a sample application and cannot be used as a substitute for real medical advice.')
image = Image.open('data/diabetes_image.jpg')
#st.image(image, use_container_width=True)
st.image(image, width='stretch')
st.write('Please fill in the details of the person under consideration in the left sidebar and click on the button below!')

age =           st.sidebar.number_input("Age in Years", 1, 150, 25, 1)
pregnancies =   st.sidebar.number_input("Number of Pregnancies", 0, 20, 0, 1)
glucose =       st.sidebar.slider("Glucose Level", 0, 400, 25, 1)
skinthickness = st.sidebar.slider("Skin Thickness", 0, 99, 20, 1)
bloodpressure = st.sidebar.slider('Blood Pressure', 0, 122, 69, 1)
insulin =       st.sidebar.slider("Insulin", 0, 846, 79, 1)
bmi =           st.sidebar.slider("BMI", 0.0, 67.1, 31.4, 0.1)
dpf =           st.sidebar.slider("Diabetics Pedigree Function", 0.000, 2.420, 0.471, 0.001)

subject_data = [pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, dpf, age]

# Main
if (st.button('Find Health Status')):
    feat_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

    transformer, model = load('models/transformer.joblib', 'models/model.joblib')
    result = inference(subject_data, transformer, model, feat_cols)
    st.write(result)
