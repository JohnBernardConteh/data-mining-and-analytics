import streamlit as st

from common import (
    APP_NAME,
    AUTHOR,
    GITHUB,
    REPOSITORY
)


# Configure the application
st.set_page_config(
    page_title=f"{APP_NAME} | {AUTHOR}",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Define application pages
home = st.Page(
    "pages/home.py",
    title="Home",
    icon="🏠",
    default=True
)

income = st.Page(
    "pages/income.py",
    title="Income Prediction",
    icon="💰"
)

clusters = st.Page(
    "pages/clusters.py",
    title="Population Segmentation",
    icon="👥"
)

retail = st.Page(
    "pages/retail.py",
    title="Market Basket Analysis",
    icon="🛒"
)

sentiment = st.Page(
    "pages/sentiment.py",
    title="Sentiment Analysis",
    icon="💬"
)


# Create sidebar branding
with st.sidebar:

    st.title("📊 Data Mining and Analytics")

    st.caption(
        "Explore data, discover patterns and evaluate models."
    )


# Organise application navigation
page = st.navigation({

    "Overview": [
        home
    ],

    "Analytics Projects": [
        income,
        clusters,
        retail,
        sentiment
    ]

})


# Display developer information
with st.sidebar:

    st.divider()

    st.markdown("### Developer")

    st.markdown(f"**{AUTHOR}**")

    st.caption(
        "Artificial Intelligence | Data Science"
    )

    st.link_button(
        "GitHub Profile",
        GITHUB,
        use_container_width=True
    )

    st.link_button(
        "View Source Code",
        REPOSITORY,
        use_container_width=True
    )


# Run the selected page
page.run()