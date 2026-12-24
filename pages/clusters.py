import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering
)
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from common import (
    load_data,
    page_header,
    footer
)


# Display page introduction
page_header(
    "👥 Population Segmentation",
    """
    Discover population groups with similar age,
    education and working-hour characteristics using
    unsupervised machine learning.
    """
)


# Load the prepared population profiles
profiles = load_data("profiles")

features = [
    "age",
    "education-num",
    "hours-per-week"
]


# Reconstruct the original observation frequencies
population = profiles.loc[
    profiles.index.repeat(
        profiles["Frequency"].astype(int)
    )
].reset_index(drop=True)


# Use a fixed sample for interactive performance
sample = population.sample(
    n=min(1200, len(population)),
    random_state=42
).reset_index(drop=True)


st.subheader("Configure the analysis")

left, right = st.columns(2)

with left:

    algorithm = st.selectbox(
        "Clustering algorithm",
        [
            "K-Means",
            "Hierarchical Clustering"
        ]
    )

with right:

    k = st.slider(
        "Number of clusters",
        min_value=2,
        max_value=8,
        value=3
    )


# Run clustering and dimensionality reduction
@st.cache_data
def run_clustering(data, algorithm, k):

    data = data.copy()

    X = data[features]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    if algorithm == "K-Means":

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

    else:

        model = AgglomerativeClustering(
            n_clusters=k
        )

    labels = model.fit_predict(X_scaled)

    data["Cluster"] = [
        f"Cluster {label + 1}"
        for label in labels
    ]

    # Calculate clustering quality
    score = silhouette_score(
        X_scaled,
        labels
    )

    # Reduce three features to two components
    pca = PCA(n_components=2)

    components = pca.fit_transform(X_scaled)

    data["PC1"] = components[:, 0]

    data["PC2"] = components[:, 1]

    variance = pca.explained_variance_ratio_

    return data, score, variance


# Calculate the K-Means elbow curve
@st.cache_data
def calculate_elbow(data):

    X_scaled = StandardScaler().fit_transform(
        data[features]
    )

    results = []

    for number in range(1, 9):

        model = KMeans(
            n_clusters=number,
            n_init=10,
            random_state=42
        )

        model.fit(X_scaled)

        results.append({
            "Clusters": number,
            "Inertia": model.inertia_
        })

    return pd.DataFrame(results)


# Generate clustering results
clustered, score, variance = run_clustering(
    sample,
    algorithm,
    k
)


st.divider()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Observations",
    f"{len(clustered):,}"
)

col2.metric(
    "Clusters",
    k
)

col3.metric(
    "Silhouette score",
    f"{score:.3f}"
)

col4.metric(
    "PCA variance retained",
    f"{variance.sum():.2%}"
)


st.caption(
    "The analysis uses a fixed random sample of up to "
    "1,200 observations for interactive performance."
)


tab1, tab2, tab3, tab4 = st.tabs([
    "PCA Visualisation",
    "3D Visualisation",
    "Cluster Profiles",
    "Cluster Evaluation"
])


with tab1:

    st.subheader("Two-dimensional PCA projection")

    fig = px.scatter(
        clustered,
        x="PC1",
        y="PC2",
        color="Cluster",
        hover_data=features,
        opacity=0.75,
        title="Population groups using PCA",
        color_discrete_sequence=px.colors.qualitative.Safe
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    left, right = st.columns(2)

    left.metric(
        "Principal Component 1",
        f"{variance[0]:.2%}"
    )

    right.metric(
        "Principal Component 2",
        f"{variance[1]:.2%}"
    )

    st.info("""
    PCA reduces the number of dimensions while retaining
    as much variation as possible.

    Clustering was performed using the three standardised
    features. PCA is used here for visualisation.
    """)


with tab2:

    st.subheader("Three-dimensional population groups")

    fig = px.scatter_3d(
        clustered,
        x="age",
        y="education-num",
        z="hours-per-week",
        color="Cluster",
        opacity=0.75,
        labels={
            "age": "Age",
            "education-num": "Education code",
            "hours-per-week": "Weekly working hours"
        },
        color_discrete_sequence=px.colors.qualitative.Safe
    )

    fig.update_traces(
        marker=dict(size=4)
    )

    fig.update_layout(
        height=600,
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Rotate and zoom the chart to explore the groups."
    )


with tab3:

    st.subheader("Average characteristics by cluster")

    summary = clustered.groupby(
        "Cluster"
    ).agg(

        Individuals=("age", "size"),

        Average_Age=("age", "mean"),

        Average_Education_Code=(
            "education-num",
            "mean"
        ),

        Average_Weekly_Hours=(
            "hours-per-week",
            "mean"
        )

    ).round(2).reset_index()

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        summary,
        x="Cluster",
        y="Individuals",
        color="Cluster",
        text="Individuals",
        title="Number of observations per cluster",
        color_discrete_sequence=px.colors.qualitative.Safe
    )

    fig.update_layout(
        showlegend=False,
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Generate descriptions from computed results
    st.subheader("Cluster interpretation")

    for _, row in summary.iterrows():

        st.write(
            f"**{row['Cluster']}** contains "
            f"{int(row['Individuals'])} observations, "
            f"with an average age of "
            f"{row['Average_Age']:.1f} years, "
            f"an average education code of "
            f"{row['Average_Education_Code']:.1f} "
            f"and an average working week of "
            f"{row['Average_Weekly_Hours']:.1f} hours."
        )

    st.download_button(
        "Download Cluster Summary",
        summary.to_csv(index=False),
        file_name="cluster_summary.csv",
        mime="text/csv"
    )


with tab4:

    st.subheader("Elbow method")

    elbow = calculate_elbow(sample)

    fig = px.line(
        elbow,
        x="Clusters",
        y="Inertia",
        markers=True,
        title="K-Means elbow curve"
    )

    fig.update_traces(
        line_color="#0F766E"
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "The elbow curve always evaluates K-Means, "
        "regardless of the selected clustering algorithm."
    )

    st.subheader("Silhouette score")

    st.metric(
        "Current score",
        f"{score:.3f}"
    )

    st.markdown("""
    - **Close to 1** indicates well-separated clusters.
    - **Close to 0** indicates overlapping clusters.
    - **Below 0** suggests some observations may fit
      better in another cluster.
    """)

    st.warning("""
    Clusters are statistical groupings based on the
    selected features and algorithm. They should not
    be interpreted as fixed social categories.
    """)


footer()