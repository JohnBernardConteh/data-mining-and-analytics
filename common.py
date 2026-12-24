from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# Locate saved models and results
ROOT = Path(__file__).resolve().parent

ARTIFACTS = ROOT / "artifacts"


# Central project information
APP_NAME = "Data Mining and Analytics"

AUTHOR = "John Bernard Conteh"

GITHUB = "https://github.com/JohnBernardConteh"

REPOSITORY = f"{GITHUB}/data-mining-and-analytics"


# Load a trained machine learning model
@st.cache_resource
def load_model(name):

    path = ARTIFACTS / f"{name}.joblib"

    if not path.exists():

        st.error(
            f"Missing {name}.joblib. "
            "Run train.py to generate the models."
        )

        st.stop()

    return joblib.load(path)


# Load saved analysis results
@st.cache_data
def load_data(name):

    path = ARTIFACTS / f"{name}.csv"

    if not path.exists():

        st.error(
            f"Missing {name}.csv. "
            "Run train.py to generate the results."
        )

        st.stop()

    return pd.read_csv(path)


# Display a consistent page heading
def page_header(title, description):

    st.title(title)

    st.write(description)

    st.divider()


# Display classification performance
def show_results(name, labels):

    results = load_data(name)

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]

    st.subheader("Model performance comparison")

    display = results[
        ["Model"] + metrics
    ].copy()

    st.dataframe(
        display.style.format({
            metric: "{:.2%}"
            for metric in metrics
        }),
        hide_index=True,
        use_container_width=True
    )

    # Allow users to compare individual metrics
    selected_metric = st.selectbox(
        "Select an evaluation metric",
        metrics,
        key=f"{name}_metric"
    )

    chart_data = results.sort_values(
        selected_metric,
        ascending=True
    )

    fig = px.bar(
        chart_data,
        x=selected_metric,
        y="Model",
        orientation="h",
        text=selected_metric,
        color_discrete_sequence=["#0F766E"],
        title=f"Comparison by {selected_metric}"
    )

    fig.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside"
    )

    fig.update_xaxes(
        tickformat=".0%",
        range=[0, 1.15]
    )

    fig.update_layout(
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Display the selected model's confusion matrix
    st.subheader("Confusion matrix")

    selected_model = st.selectbox(
        "Select a model",
        results["Model"].tolist(),
        key=f"{name}_model"
    )

    row = results[
        results["Model"] == selected_model
    ].iloc[0]

    matrix = [
        [int(row["TN"]), int(row["FP"])],
        [int(row["FN"]), int(row["TP"])]
    ]

    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Teal",
        labels={
            "x": "Predicted class",
            "y": "Actual class",
            "color": "Observations"
        },
        title=selected_model
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Explain the evaluation metrics
    with st.expander("Understanding the evaluation metrics"):

        st.markdown("""
        **Accuracy**

        The proportion of all predictions that were correct.

        **Precision**

        The proportion of predicted positive cases that
        were actually positive.

        **Recall**

        The proportion of actual positive cases that
        the model correctly identified.

        **F1-score**

        The harmonic mean of precision and recall.

        **Confusion matrix**

        A table showing correct predictions and
        classification errors.
        """)

        st.caption(
            f"Positive class for these metrics: {labels[1]}"
        )


# Display application footer
def footer():

    st.divider()

    st.caption(
        f"Developed by {AUTHOR} | {APP_NAME}"
    )

    st.markdown(
        f"[GitHub Profile]({GITHUB}) · "
        f"[Source Code]({REPOSITORY})"
    )