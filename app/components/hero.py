import streamlit as st


def show_hero():

    st.markdown(
        """
        <div class="hero">

            <div class="hero-badge">
                AI Surveillance System
            </div>

            <h1 class="hero-title">
                SkySentinel AI
            </h1>

            <p class="hero-subtitle">
                AI-powered Bird & Drone Classification
            </p>

            <p class="hero-description">
                Upload an aerial image and let the model classify whether the
                detected flying object is a bird or a drone using a trained
                EfficientNetB0 deep learning model.
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )