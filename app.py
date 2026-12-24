
import streamlit as st
import joblib
import os

# ===================================
# PAGE CONFIGURATION
# ===================================

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# ===================================
# LOAD MODEL
# ===================================

if not os.path.exists("fake_news_model.pkl"):
    st.error("Model not found. Run train_model.py first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load("fake_news_model.pkl")

model = load_model()

# ===================================
# WEBSITE DESIGN
# ===================================

st.title("📰 Fake News Detection System")

st.subheader("Machine Learning Based News Classification")

st.write(
    "Enter an English news headline or complete article "
    "to analyze its predicted classification."
)

st.divider()

# ===================================
# NEWS INPUT
# ===================================

news = st.text_area(
    "Enter News Text",
    height=220,
    placeholder="Paste your news here..."
)

threshold = st.slider(
    "Confidence threshold (%)",
    50,
    95,
    65
) / 100

# ===================================
# PREDICTION
# ===================================

if st.button("Detect News", type="primary"):

    if not news.strip():

        st.warning("Please enter news text.")

    elif len(news.strip()) < 20:

        st.warning("Please enter at least 20 characters.")

    else:

        probabilities = model.predict_proba([news])[0]

        classes = model.classes_

        index = probabilities.argmax()

        prediction = classes[index]

        confidence = probabilities[index]

        st.divider()

        st.subheader("Detection Result")

        if confidence < threshold:

            st.warning(
                "⚠️ UNCERTAIN - Model cannot decide confidently."
            )

        elif prediction == "REAL":

            st.success("🟢 REAL NEWS - Model prediction")

        else:

            st.error("🔴 FAKE NEWS - Model prediction")

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.subheader("Class Probabilities")

        for label, probability in zip(classes, probabilities):

            st.write(
                f"{label}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))

        st.info(
            "This is an ML prediction based on learned text patterns, "
            "not independent verification of the news."
        )

# ===================================
# FOOTER
# ===================================

st.divider()

st.caption(
    "Final Year Project | Fake News Detection Using Machine Learning"
)
