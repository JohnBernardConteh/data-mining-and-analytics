from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.naive_bayes import MultinomialNB

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from mlxtend.frequent_patterns import apriori, association_rules


# Set project directories
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
ARTIFACTS = ROOT / "artifacts"

ARTIFACTS.mkdir(exist_ok=True)

SEED = 42


# Calculate classification performance
def evaluate_model(name, y_test, predictions):

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# Load and clean the income dataset
def load_income_data():

    df = pd.read_csv(
        DATA / "adult_T3.csv",
        skipinitialspace=True
    )

    df.columns = df.columns.str.strip()

    for column in df.select_dtypes(include="object"):
        df[column] = df[column].str.strip()

    df = df.replace("?", np.nan)

    return df


# Train income classification models
def train_income():

    print("Training income classification models...")

    df = load_income_data()

    numeric_features = [
        "age",
        "education-num",
        "hours-per-week",
        "capital-gain",
        "capital-loss"
    ]

    categorical_features = [
        "workclass",
        "occupation",
        "marital-status"
    ]

    # Standardise income labels
    df["income"] = df["income"].str.rstrip(".")

    df = df[
        df["income"].isin(["<=50K", ">50K"])
    ].copy()

    for column in numeric_features:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    X = df[numeric_features + categorical_features]

    y = (df["income"] == ">50K").astype(int)

    # Separate training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=SEED
    )

    # Prepare numerical variables
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Prepare categorical variables
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Combine preprocessing operations
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=SEED,
            n_jobs=-1
        ),

        "Support Vector Machine": SVC(),

        "K-Nearest Neighbours": KNeighborsClassifier(
            n_neighbors=7
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            random_state=SEED
        )
    }

    results = []

    # Train and evaluate each classifier
    for name, model in models.items():

        print(f"Training {name}")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results.append(
            evaluate_model(name, y_test, predictions)
        )

        # Save Random Forest for interactive predictions
        if name == "Random Forest":

            categories = {
                column: sorted(
                    X_train[column].dropna().unique().tolist()
                )
                for column in categorical_features
            }

            joblib.dump(
                {
                    "model": pipeline,
                    "categories": categories,
                    "model_name": name
                },
                ARTIFACTS / "income.joblib",
                compress=3
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        ARTIFACTS / "income.csv",
        index=False
    )

    print(results_df)


# Prepare population profiles for clustering
def prepare_profiles():

    print("Preparing population profiles...")

    df = load_income_data()

    features = [
        "age",
        "education-num",
        "hours-per-week"
    ]

    profiles = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    ).dropna()

    # Count repeated combinations of characteristics
    profiles = (
        profiles.value_counts()
        .reset_index(name="Frequency")
    )

    profiles.to_csv(
        ARTIFACTS / "profiles.csv",
        index=False
    )

    print("Population profiles saved.")


# Generate market basket association rules
def train_retail():

    print("Generating association rules...")

    countries = {
        "Portugal": 0.05,
        "Sweden": 0.05,
        "UK": 0.01
    }

    columns = [
        "Antecedent",
        "Consequent",
        "Baskets",
        "Support",
        "Confidence",
        "Lift"
    ]

    for country, support in countries.items():

        print(f"Processing {country}")

        basket = pd.read_csv(
            DATA / f"{country}_online_retail.csv",
            index_col=0,
            low_memory=False
        )

        basket.columns = basket.columns.str.strip()

        # Remove non-product charges
        basket = basket.drop(
            columns=["POSTAGE", "DOTCOM POSTAGE", "Manual"],
            errors="ignore"
        )

        # Convert purchased quantities into True or False
        basket = basket.apply(
            pd.to_numeric,
            errors="coerce"
        ).fillna(0).gt(0)

        # Keep products satisfying minimum support
        basket = basket.loc[
            :,
            basket.mean() >= support
        ]

        output = pd.DataFrame(columns=columns)

        if basket.shape[1] >= 2:

            frequent_items = apriori(
                basket,
                min_support=support,
                use_colnames=True,
                max_len=2,
                low_memory=True
            )

            has_pairs = (
                frequent_items["itemsets"]
                .apply(len)
                .eq(2)
                .any()
            )

            if has_pairs:

                rules = association_rules(
                    frequent_items,
                    num_itemsets=len(basket),
                    metric="confidence",
                    min_threshold=0.10
                )

                if not rules.empty:

                    output = pd.DataFrame({

                        "Antecedent": rules[
                            "antecedents"
                        ].apply(
                            lambda x: ", ".join(sorted(x))
                        ),

                        "Consequent": rules[
                            "consequents"
                        ].apply(
                            lambda x: ", ".join(sorted(x))
                        ),

                        "Baskets": (
                            rules["support"] * len(basket)
                        ).round().astype(int),

                        "Support": rules["support"],

                        "Confidence": rules["confidence"],

                        "Lift": rules["lift"]
                    })

                    output = output.sort_values(
                        "Lift",
                        ascending=False
                    )

        output.to_csv(
            ARTIFACTS / f"{country}.csv",
            index=False
        )

        print(f"{country}: {len(output)} rules saved.")


# Train sentiment classification models
def train_sentiment():

    print("Training sentiment classification models...")

    df = pd.read_csv(
        DATA / "Tweets.csv",
        encoding="utf-8"
    )

    df.columns = df.columns.str.strip()

    df = df.dropna(
        subset=["tweet", "sentiment"]
    ).copy()

    df["tweet"] = df["tweet"].astype(str).str.strip()

    df = df[df["tweet"] != ""].copy()

    df["sentiment"] = pd.to_numeric(
        df["sentiment"],
        errors="raise"
    )

    if set(df["sentiment"].unique()) != {0, 1}:
        raise ValueError(
            "Expected sentiment labels 0 and 1."
        )

    # Prevent duplicate text appearing in both splits
    df = df.drop_duplicates(subset="tweet")

    X = df["tweet"]

    y = df["sentiment"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=SEED
    )

    # Convert text into numerical features
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        lowercase=True,
        stop_words=None
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)

    X_test_tfidf = vectorizer.transform(X_test)

    models = {

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=SEED,
            n_jobs=-1
        ),

        "Linear SVM": LinearSVC(
            random_state=SEED
        ),

        "K-Nearest Neighbours": KNeighborsClassifier(
            n_neighbors=7,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=30,
            random_state=SEED
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            C=2.0,
            random_state=SEED
        ),

        "Naive Bayes": MultinomialNB(
            alpha=0.5
        )
    }

    results = []

    for name, model in models.items():

        print(f"Training {name}")

        model.fit(X_train_tfidf, y_train)

        predictions = model.predict(X_test_tfidf)

        results.append(
            evaluate_model(name, y_test, predictions)
        )

        # Save Logistic Regression for the live application
        if name == "Logistic Regression":

            joblib.dump(
                {
                    "model": model,
                    "vectorizer": vectorizer,
                    "model_name": name
                },
                ARTIFACTS / "tweets.joblib",
                compress=3
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        ARTIFACTS / "tweets.csv",
        index=False
    )

    print(results_df)


# Run all training and preparation tasks
if __name__ == "__main__":

    train_income()

    prepare_profiles()

    train_retail()

    train_sentiment()

    print("All models and results generated successfully.")