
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
