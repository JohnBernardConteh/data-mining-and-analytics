import plotly.express as px
import streamlit as st

from common import (
    load_data,
    page_header,
    footer
)


# Display page introduction
page_header(
    "🛒 Market Basket Analysis",
    """
    Discover products frequently purchased together
    and explore potential cross-selling opportunities
    across three retail markets.
    """
)


# Select the retail market
country = st.selectbox(
    "Select a retail market",
    ["Portugal", "Sweden", "UK"]
)


rules = load_data(country)


if rules.empty:

    st.warning(
        "No association rules were generated for this market."
    )

    footer()

    st.stop()


# Set country-specific minimum support
minimum_support = (
    0.01 if country == "UK" else 0.05
)


st.subheader("Filter association rules")

col1, col2, col3 = st.columns(3)

with col1:

    support = st.slider(
        "Minimum support",
        min_value=minimum_support,
        max_value=1.0,
        value=minimum_support,
        step=0.01,
        format="%.2f"
    )

with col2:

    confidence = st.slider(
        "Minimum confidence",
        min_value=0.10,
        max_value=1.0,
        value=0.30,
        step=0.05
    )

with col3:

    maximum_lift = max(
        2.0,
        float(rules["Lift"].max())
    )

    lift = st.slider(
        "Minimum lift",
        min_value=0.0,
        max_value=maximum_lift,
        value=1.0,
        step=0.1
    )


# Apply the selected filters
filtered = rules[
    (rules["Support"] >= support)
    & (rules["Confidence"] >= confidence)
    & (rules["Lift"] >= lift)
].copy()


st.divider()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Available rules",
    f"{len(rules):,}"
)

col2.metric(
    "Matching rules",
    f"{len(filtered):,}"
)

col3.metric(
    "Highest matching lift",
    (
        f"{filtered['Lift'].max():.2f}"
        if not filtered.empty
        else "N/A"
    )
)


if filtered.empty:

    st.warning(
        "No rules match your selection. "
        "Try reducing the thresholds."
    )

    footer()

    st.stop()


tab1, tab2, tab3, tab4 = st.tabs([
    "Association Rules",
    "Product Recommendations",
    "Visual Analysis",
    "Methodology"
])


with tab1:

    st.subheader("Explore purchasing patterns")

    search = st.text_input(
        "Search for a product",
        placeholder="Enter a product name"
    )

    display = filtered.copy()

    if search.strip():

        display = display[

            display["Antecedent"].str.contains(
                search.strip(),
                case=False,
                na=False,
                regex=False
            )

            |

            display["Consequent"].str.contains(
                search.strip(),
                case=False,
                na=False,
                regex=False
            )
        ]

    display = display.sort_values(
        "Lift",
        ascending=False
    )

    st.caption(
        f"Showing {len(display):,} association rules."
    )

    st.dataframe(
        display.head(500).style.format({
            "Support": "{:.2%}",
            "Confidence": "{:.2%}",
            "Lift": "{:.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The table displays up to 500 rules. "
        "Download the CSV for all matching rules."
    )

    st.download_button(
        "Download Association Rules",
        display.to_csv(index=False),
        file_name=f"{country}_association_rules.csv",
        mime="text/csv"
    )


with tab2:

    st.subheader("Explore related products")

    products = sorted(
        filtered["Antecedent"].dropna().unique()
    )

    selected_product = st.selectbox(
        "Select a product",
        products
    )

    recommendations = filtered[
        filtered["Antecedent"] == selected_product
    ].sort_values(
        ["Confidence", "Lift"],
        ascending=False
    ).head(10)

    st.write(
        f"Products associated with **{selected_product}**"
    )

    st.dataframe(
        recommendations[[
            "Consequent",
            "Baskets",
            "Support",
            "Confidence",
            "Lift"
        ]].style.format({
            "Support": "{:.2%}",
            "Confidence": "{:.2%}",
            "Lift": "{:.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    # Explain the highest-confidence rule
    best = recommendations.iloc[0]

    st.success(
        f"Among the analysed baskets containing "
        f"{selected_product}, "
        f"{best['Confidence']:.2%} also contained "
        f"{best['Consequent']}."
    )

    st.info(
        f"The lift for this association is "
        f"{best['Lift']:.2f}. "
        "Lift compares the observed co-purchase rate "
        "with the rate expected under independence."
    )


with tab3:

    st.subheader("Support, confidence and lift")

    plot_data = filtered.nlargest(
        1000,
        "Lift"
    )

    fig = px.scatter(
        plot_data,
        x="Support",
        y="Confidence",
        size="Lift",
        color="Lift",
        hover_data=[
            "Antecedent",
            "Consequent",
            "Baskets"
        ],
        color_continuous_scale="Teal",
        title=f"Association rules in {country}"
    )

    fig.update_xaxes(
        tickformat=".1%"
    )

    fig.update_yaxes(
        tickformat=".1%"
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "The scatter plot displays up to 1,000 rules "
        "with the highest lift."
    )

    # Display the strongest product associations
    top_rules = filtered.nlargest(
        10,
        "Lift"
    ).copy()

    top_rules["Rule"] = (
        top_rules["Antecedent"]
        + " → "
        + top_rules["Consequent"]
    )

    fig = px.bar(
        top_rules.sort_values("Lift"),
        x="Lift",
        y="Rule",
        orientation="h",
        color="Lift",
        color_continuous_scale="Teal",
        title="Top 10 association rules by lift"
    )

    fig.update_layout(
        height=550,
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with tab4:

    st.subheader("Business question")

    st.write("""
    Which products are frequently purchased together,
    and how could these relationships inform retail
    recommendations?
    """)

    st.subheader("Apriori algorithm")

    st.write("""
    Apriori identifies frequent combinations of products
    within customer transactions.

    This analysis considers pairs of products.
    """)

    st.subheader("Understanding the metrics")

    st.markdown("""
    **Support**

    The proportion of all baskets containing both products.

    **Confidence**

    The proportion of baskets containing product A
    that also contain product B.

    **Lift**

    How frequently products occur together compared
    with what would be expected if their purchases
    were independent.

    - Lift greater than 1 indicates a positive association.
    - Lift equal to 1 indicates independence.
    - Lift below 1 indicates a negative association.
    """)

    st.subheader("Minimum training thresholds")

    st.markdown("""
    | Country | Minimum support | Minimum confidence |
    |---|---:|---:|
    | Portugal | 5% | 10% |
    | Sweden | 5% | 10% |
    | UK | 1% | 10% |
    """)

    st.warning("""
    Purchasing associations do not establish causation.
    Recommendations should be evaluated using additional
    business information and customer testing.
    """)


footer()