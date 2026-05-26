import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌸",
    layout="wide"
)

# Load dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = [iris.target_names[i] for i in iris.target]

# Train model
X = df.iloc[:, :-1]
y = iris.target

model = RandomForestClassifier()
model.fit(X, y)

# Title
st.title("🌸 Iris Species Predictor")
st.markdown("AI-powered Iris flower classification dashboard")

# Sidebar input
st.sidebar.header("Flower Measurements")

sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
sepal_width = st.sidebar.slider("Sepal Width (cm)", 2.0, 5.0, 3.0)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.0)
petal_width = st.sidebar.slider("Petal Width (cm)", 0.1, 3.0, 1.2)

input_data = pd.DataFrame({
    "sepal length (cm)": [sepal_length],
    "sepal width (cm)": [sepal_width],
    "petal length (cm)": [petal_length],
    "petal width (cm)": [petal_width]
})

prediction = model.predict(input_data)
probability = model.predict_proba(input_data)

# Dataset preview
st.subheader("Dataset Preview")
st.dataframe(df.head(15), use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    fig1 = px.pie(df, names="species", title="Species Distribution")
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    corr = df.iloc[:, :-1].corr()
    fig2 = px.imshow(corr, text_auto=True, title="Feature Correlation")
    st.plotly_chart(fig2, use_container_width=True)

# Prediction
st.subheader("Prediction Result")

predicted_species = iris.target_names[prediction[0]]

st.success(f"Predicted Species: {predicted_species}")

prob_df = pd.DataFrame({
    "Species": iris.target_names,
    "Confidence": probability[0]
})

fig3 = px.bar(
    prob_df,
    x="Species",
    y="Confidence",
    title="Prediction Confidence"
)

st.plotly_chart(fig3, use_container_width=True)