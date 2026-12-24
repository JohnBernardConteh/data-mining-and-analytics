import pandas as pd
import plotly.express as px
import streamlit as st

from common import (
    load_model,
    page_header,
    show_results,
    footer
)


# Update these names after confirming dataset documentation
SENTIMENT_LABELS = {
    0: "Class 0",
    1: "Class 1"
}


# Display page introduction
page_header(
    "💬 Sentiment Analysis",
    """
    Explore how Natural Language Processing and machine
    learning can classify sentiment in social media text.
    """
)


# Load the saved model and text vectorizer
bundle = load_model("tweets")

model = bundle["model"]

vectorizer = bundle["vectorizer"]


tab1, tab2, tab3 = st.tabs([
    "Analyse Text",
    "Model Performance",
    "Methodology"
])


with tab1:

    st.subheader("Enter a message")

    st.write(
        "Enter a short review, comment or social media post."
    )

    examples = {

        "Write my own message": "",

        "Example 1":
            "I really enjoyed the service today. "
            "Everything was excellent.",

        "Example 2":
            "I am disappointed with this product. "
            "It stopped working after one day.",

        "Example 3":
            "The delivery arrived this morning."
    }

    selected_example = st.selectbox(
        "Choose an example",
        list(examples.keys())
    )

    text = st.text_area(
        "Text to analyse",
        value=examples[selected_example],
        height=160,
        max_chars=2000,
        placeholder="Enter your message here...",
        key=f"text_{selected_example}"
    )

    analyse = st.button(
        "Analyse Sentiment",
        type="primary",
        use_container_width=True
    )


    if analyse:

        if not text.strip():

            st.warning(
                "Please enter some text."
            )

        else:

            # Convert user text into TF-IDF features
            transformed_text = vectorizer.transform(
                [text.strip()]
            )

            if transformed_text.nnz == 0:

                st.warning(
                    "The message contains no recognised "
                    "terms from the training vocabulary."
                )

            else:

                prediction = int(
                    model.predict(transformed_text)[0]
                )

                probabilities = model.predict_proba(
                    transformed_text
                )[0]

                labels = [
                    SENTIMENT_LABELS[int(label)]
                    for label in model.classes_
                ]

                st.subheader("Classification results")

                left, right = st.columns(2)

                left.metric(
                    "Predicted sentiment",
                    SENTIMENT_LABELS[prediction]
                )

                right.metric(
                    "Predicted class probability",
                    f"{max(probabilities):.2%}"
                )

                probability_df = pd.DataFrame({

                    "Sentiment": labels,

                    "Probability": probabilities
                })

                fig = px.bar(
                    probability_df,
                    x="Sentiment",
                    y="Probability",
                    color="Sentiment",
                    text="Probability",
                    color_discrete_sequence=[
                        "#17365D",
                        "#0F766E"
                    ]
                )

                fig.update_traces(
                    texttemplate="%{text:.2%}",
                    textposition="outside"
                )

                fig.update_yaxes(
                    tickformat=".0%",
                    range=[0, 1.15]
                )

                fig.update_layout(
                    showlegend=False,
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    f"Prediction model: "
                    f"{bundle['model_name']}"
                )

                # Display terms recognised by the vectorizer
                terms = vectorizer.get_feature_names_out()

                recognised_terms = terms[
                    transformed_text.indices
                ]

                with st.expander("Recognised text features"):

                    st.write(
                        ", ".join(recognised_terms)
                    )

                    st.caption(
                        "These terms were recognised by "
                        "the vectorizer. Their presence "
                        "alone does not explain the prediction."
                    )

                st.info("""
                The predictions use the original numerical
                sentiment labels from the training dataset.
                """)


with tab2:

    show_results(
        "tweets",
        [
            SENTIMENT_LABELS[0],
            SENTIMENT_LABELS[1]
        ]
    )


with tab3:

    st.subheader("Business question")

    st.write("""
    Can machine learning identify sentiment patterns
    in short social media messages?
    """)

    st.subheader("Text preprocessing")

    st.markdown("""
    - Removal of missing text
    - Removal of empty messages
    - Removal of duplicate messages
    - Lowercase conversion
    - TF-IDF vectorisation
    - Unigram and bigram extraction
    """)

    st.subheader("TF-IDF")

    st.write("""
    Term Frequency-Inverse Document Frequency converts
    text into numerical features.

    Words and phrases receive weights based on their
    frequency within a message and across the training
    collection.
    """)

    st.subheader("Models evaluated")

    st.markdown("""
    - Random Forest
    - Linear Support Vector Machine
    - K-Nearest Neighbours
    - Decision Tree
    - Logistic Regression
    - Multinomial Naive Bayes
    """)

    st.subheader("Potential applications")

    st.markdown("""
    - Customer feedback analysis
    - Product review analysis
    - Social media monitoring
    - Customer service analytics
    - Brand perception research
    """)

    st.warning("""
    Sentiment classifiers may struggle with sarcasm,
    slang, spelling errors and messages containing
    mixed emotions.

    The model may also perform differently on text
    from other sources.
    """)


footer()
