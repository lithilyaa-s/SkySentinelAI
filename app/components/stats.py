import streamlit as st


def show_stats():

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Model",
            "EfficientNetB0"
        )

    with col2:
        st.metric(
            "Accuracy",
            "98%"
        )

    with col3:
        st.metric(
            "Dataset",
            "3319 Images"
        )