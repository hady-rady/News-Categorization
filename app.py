import streamlit as st
import pandas as pd
import altair as alt
from predict_news import predict_news

st.set_page_config(page_title="News Classifier", page_icon="📰", layout="centered")

st.title("📰 News Category Classifier")
st.write("Type or paste an English news text, then click **Predict** to see its category.")

user_text = st.text_area("News Text", height=200)

if st.button("Predict"):
    if user_text.strip() == "":
        st.warning("Please enter some text first.")
    else:
        label, prob, probs_dict = predict_news(user_text)


        st.success(f"Prediction: **{label}**")
        st.write(f"Confidence: `{prob:.3f}`")


        if probs_dict is not None and len(probs_dict) > 0:
            st.subheader("Class Probabilities")


            df_probs = pd.DataFrame({
                "Category": list(probs_dict.keys()),
                "Probability": list(probs_dict.values())
            }).sort_values("Probability", ascending=False)

            df_probs = df_probs.reset_index(drop=True)


            chart = (
                alt.Chart(df_probs)
                .mark_bar()
                .encode(
                    x=alt.X("Category:N", sort="-y", title="Category"),
                    y=alt.Y("Probability:Q",
                            scale=alt.Scale(domain=[0, 1]),
                            title="Probability"),
                    color="Category:N"
                )
            )

            text = (
                alt.Chart(df_probs)
                .mark_text(dy=-5, fontSize=14)
                .encode(
                    x="Category:N",
                    y="Probability:Q",
                    text=alt.Text("Probability:Q", format=".3f")
                )
            )

            st.altair_chart(chart + text, use_container_width=True)
        else:
            st.info("No probability distribution available for this model.")
else:
    st.info("Enter a news text above and click **Predict**.")

