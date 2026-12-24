import streamlit as st

from common import (
    APP_NAME,
    REPOSITORY,
    footer
)


# Display the project introduction
st.title("📊 Data Mining and Analytics")

st.markdown("""
### Discovering patterns and making predictions from data

Explore how machine learning and data mining techniques
can be applied to income prediction, population segmentation,
customer purchasing behaviour and social media sentiment.

This interactive application allows you to compare models,
explore visualisations and generate predictions using
real-world datasets.
""")


# Display project statistics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Analytics Projects", 4)

col2.metric("Datasets", 5)

col3.metric("Classifier Evaluations", 10)

col4.metric("Retail Markets", 3)


st.divider()

st.header("Explore the projects")


# First row of projects
left, right = st.columns(2)

with left:

    with st.container(border=True):

        st.subheader("💰 Income Prediction")

        st.write("""
        Explore how demographic, educational and employment
        characteristics relate to income classification.
        """)

        st.markdown("""
        **Techniques**

        - Random Forest
        - Support Vector Machine
        - K-Nearest Neighbours
        - Decision Tree
        """)

        st.page_link(
            "pages/income.py",
            label="Explore Income Prediction",
            icon="➡️"
        )


with right:

    with st.container(border=True):

        st.subheader("👥 Population Segmentation")

        st.write("""
        Discover groups of individuals with similar
        age, education and working-hour characteristics.
        """)

        st.markdown("""
        **Techniques**

        - K-Means Clustering
        - Hierarchical Clustering
        - Principal Component Analysis
        - Silhouette Analysis
        """)

        st.page_link(
            "pages/clusters.py",
            label="Explore Population Segmentation",
            icon="➡️"
        )


# Second row of projects
left, right = st.columns(2)

with left:

    with st.container(border=True):

        st.subheader("🛒 Market Basket Analysis")

        st.write("""
        Discover products frequently purchased together
        across three different retail markets.
        """)

        st.markdown("""
        **Techniques**

        - Apriori Algorithm
        - Association Rule Mining
        - Support and Confidence
        - Lift Analysis
        """)

        st.page_link(
            "pages/retail.py",
            label="Explore Market Basket Analysis",
            icon="➡️"
        )


with right:

    with st.container(border=True):

        st.subheader("💬 Sentiment Analysis")

        st.write("""
        Explore how machine learning can identify
        sentiment patterns in social media text.
        """)

        st.markdown("""
        **Techniques**

        - Natural Language Processing
        - TF-IDF Vectorisation
        - Text Classification
        - Model Evaluation
        """)

        st.page_link(
            "pages/sentiment.py",
            label="Explore Sentiment Analysis",
            icon="➡️"
        )


st.divider()

st.header("Technical approach")

st.markdown("""
The application follows a structured data science workflow.

1. Data collection and preparation
2. Data cleaning and preprocessing
3. Feature selection and transformation
4. Machine learning model development
5. Model evaluation and interpretation
6. Interactive visualisation and deployment
""")


st.header("Technologies")

st.info(
    "Python • Pandas • NumPy • Scikit-learn • "
    "MLxtend • Plotly • Streamlit • Joblib"
)


# Developer background
st.header("About the developer")

st.markdown("""
**John Bernard Conteh**

I have a background in Artificial Intelligence, Physics,
Software Engineering, banking and education.

My research interests include Explainable AI,
Algorithmic Fairness, Trustworthy Machine Learning,
Probability Calibration and Uncertainty Quantification.

I am particularly interested in applying these techniques
to financial decision-making and social impact.
""")


st.link_button(
    "View Project on GitHub",
    REPOSITORY
)


st.warning("""
This application is intended for educational and
portfolio demonstration purposes. Its predictions
should not be used to make decisions about individuals.
""")


footer()