import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

tfidf = pickle.load(open("tfidf.pkl", "rb"))
model = pickle.load(open("sentiment_model.pkl", "rb"))

st.set_page_config(
    page_title="Social Media Opinion Mining",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Social Media Opinion Mining")
st.write("Analyze the sentiment of social media comments using Machine Learning.")

st.markdown("---")

user_input = st.text_area(
    "Enter a Comment",
    height=150
)

if st.button("Predict Sentiment"):

    if user_input.strip() == "":
        st.warning("Please enter a comment.")

    else:

        vector = tfidf.transform([user_input])

        prediction = model.predict(vector)[0]

        st.success(f"Predicted Sentiment : **{prediction}**")

        # Save Prediction History

        history = pd.DataFrame({
            "Comment":[user_input],
            "Prediction":[prediction]
        })

        st.session_state.setdefault("history", pd.DataFrame())

        st.session_state.history = pd.concat(
            [st.session_state.history, history],
            ignore_index=True
        )

if "history" in st.session_state:

    st.markdown("---")

    st.subheader("Prediction History")

    st.dataframe(st.session_state.history)

if "history" in st.session_state:

    st.subheader("Prediction Distribution")

    counts = st.session_state.history["Prediction"].value_counts()

    fig, ax = plt.subplots(figsize=(6,4))

    counts.plot(
        kind="bar",
        color=["green","red","blue","orange"],
        ax=ax
    )

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    ax.set_title("Predicted Sentiment Distribution")

    st.pyplot(fig)


if "history" in st.session_state:

    csv = st.session_state.history.to_csv(index=False)

    st.download_button(
        label="Download Prediction Report",
        data=csv,
        file_name="prediction_report.csv",
        mime="text/csv"
    )
