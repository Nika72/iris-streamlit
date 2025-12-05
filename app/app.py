# app/app.py
import streamlit as st
from predict import predict, predict_proba

# Page configuration
st.set_page_config(
    page_title="Iris Species Classifier",
    page_icon=" ",
    layout="centered"
)

# Custom CSS to force light theme
st.markdown("""
    <style>
        /* Force light theme */
        .stApp {
            background-color: white;
            color: black;
        }
        
        /* Ensure all text is dark */
        .stMarkdown, .stText, p, span, div {
            color: black !important;
        }
        
        /* Input fields */
        .stNumberInput input {
            background-color: #f0f2f6;
            color: black;
        }
        
        /* Headers */
        h1, h2, h3, h4, h5, h6 {
            color: black !important;
        }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title(" Iris Species Classifier")
st.write("Enter the measurements of an Iris flower to predict its species.")

# Create input form
st.subheader("Flower Measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1,
        help="Length of the sepal in centimeters"
    )
    
    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1,
        help="Length of the petal in centimeters"
    )

with col2:
    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1,
        help="Width of the sepal in centimeters"
    )
    
    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1,
        help="Width of the petal in centimeters"
    )

# Predict button
if st.button(" Predict Species", type="primary", use_container_width=True):
    # Gather features
    features = [sepal_length, sepal_width, petal_length, petal_width]
    
    # Make prediction
    species = predict(features)
    probabilities = predict_proba(features)
    
    # Display results
    st.success(f"### Predicted Species: **{species.capitalize()}**")
    
    # Display probabilities
    st.subheader("Prediction Confidence")
    for sp, prob in probabilities.items():
        st.progress(prob, text=f"{sp.capitalize()}: {prob:.2%}")

# Add information section
# with st.expander("ℹ About the Iris Dataset"):
#     st.write("""
#     The Iris dataset contains measurements of 150 iris flowers from three species:
#     - **Setosa**: Typically has smaller petals
#     - **Versicolor**: Medium-sized petals
#     - **Virginica**: Larger petals
    
#     The model uses four features to make predictions:
#     - Sepal length and width
#     - Petal length and width
#     """)

# st.divider()
# st.caption("Built with Streamlit and scikit-learn")