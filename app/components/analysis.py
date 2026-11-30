import streamlit as st


def show_analysis(image, predict_function):

    st.markdown(
        """
        <div class="section-heading">
            AI Analysis
        </div>
        """,
        unsafe_allow_html=True
    )

    if image is None:

        st.info("Upload an image to begin analysis.")

        return

    label, confidence, probs = predict_function(image)

    bird_prob = float(probs[0]) * 100
    drone_prob = float(probs[1]) * 100

    icon = "🦅" if label == "bird" else "🚁"

    st.markdown(
        f"""
        <div class="prediction-card">

            <div class="prediction-icon">
                {icon}
            </div>

            <div class="prediction-label">
                {label.upper()}
            </div>

            <div class="prediction-confidence">
                {confidence*100:.2f}% Confidence
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**Bird**")
    st.progress(bird_prob / 100)
    st.caption(f"{bird_prob:.2f}%")

    st.markdown("**Drone**")
    st.progress(drone_prob / 100)
    st.caption(f"{drone_prob:.2f}%")