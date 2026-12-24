# Data Mining and Analytics

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://data-mining-and-analytics.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Data Science](https://img.shields.io/badge/Data-Science-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

An interactive data mining and analytics application exploring
income prediction, population segmentation, market basket analysis
and sentiment classification using real-world datasets.

Developed by **John Bernard Conteh**.

[GitHub Profile](https://github.com/JohnBernardConteh)

## Project Overview

This project demonstrates how data mining and machine learning
techniques can be applied to practical analytical problems.

The application combines data preprocessing, predictive
modelling, model evaluation, interactive visualisation
and deployment within a single Streamlit application.

The project covers four analytical areas.

- Income Prediction
- Population Segmentation
- Market Basket Analysis
- Sentiment Analysis

## 1. Income Prediction

### Objective

Predict whether an individual's annual income exceeds
$50,000 using selected demographic, educational and
employment characteristics.

### Machine Learning Models

- Random Forest
- Support Vector Machine
- K-Nearest Neighbours
- Decision Tree

### Techniques

- Missing-value treatment
- One-hot encoding
- Numerical standardisation
- Stratified train-test splitting
- Classification
- Probability estimation

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The application allows users to enter hypothetical
individual characteristics and generate income predictions.

## 2. Population Segmentation

### Objective

Identify groups of individuals with similar demographic,
educational and working-hour characteristics.

### Techniques

- K-Means Clustering
- Agglomerative Hierarchical Clustering
- Principal Component Analysis
- Elbow Method
- Silhouette Score
- Three-dimensional visualisation

Users can change the number of clusters, compare
clustering algorithms and explore the characteristics
of each population segment.

The interactive analysis uses a fixed sample of up
to 1,200 observations.

## 3. Market Basket Analysis

### Objective

Discover products frequently purchased together and
identify potential cross-selling opportunities.

### Retail Markets

- Portugal
- Sweden
- United Kingdom

### Techniques

- Apriori Algorithm
- Frequent Itemset Mining
- Association Rule Mining

### Evaluation Measures

- Support
- Confidence
- Lift

Users can filter association rules, search for products,
explore related products and download results.

## 4. Sentiment Analysis

### Objective

Classify sentiment patterns in social media messages
using Natural Language Processing.

### Machine Learning Models

- Random Forest
- Linear Support Vector Machine
- K-Nearest Neighbours
- Decision Tree
- Logistic Regression
- Multinomial Naive Bayes

### Techniques

- Text preprocessing
- TF-IDF vectorisation
- Unigram and bigram extraction
- Text classification
- Model evaluation

The application retains the original numerical sentiment
labels until their meanings are verified against the
dataset documentation.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| MLxtend | Association rule mining |
| Plotly | Interactive visualisation |
| Streamlit | Web application |
| Joblib | Model persistence |

## Project Structure

```text
data-mining-and-analytics/
├── app.py
├── common.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
├── artifacts/
└── pages/
    ├── home.py
    ├── income.py
    ├── clusters.py
    ├── retail.py
    └── sentiment.py
```

## Installation

Python 3.12 is recommended.

### Clone the repository

```bash
git clone https://github.com/JohnBernardConteh/data-mining-and-analytics.git
```

### Navigate to the project

```bash
cd data-mining-and-analytics
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the environment on Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the application

```bash
python -m streamlit run app.py
```

## Reproducing the Analysis

The application uses previously generated models and
analysis results stored in the artifacts directory.

To reproduce the analysis, place the authorised source
datasets in the data directory.

```text
data/
├── adult_T3.csv
├── Portugal_online_retail.csv
├── Sweden_online_retail.csv
├── UK_online_retail.csv
└── Tweets.csv
```

The retail datasets must contain transaction-by-product
basket matrices with transaction identifiers in the
first column.

Run the training script.

```bash
python train.py
```

The script generates the trained models and evaluation
results required by the application.

## Model Evaluation

Classification models use stratified 80/20 training
and testing splits with a random seed of 42.

Data preprocessing is fitted using the training data.

Classification performance is evaluated using accuracy,
precision, recall, F1-score and confusion matrices.

Clustering is evaluated using silhouette scores and
the K-Means elbow method.

Association rules are evaluated using support,
confidence and lift.

## Responsible Use and Limitations

This project is intended for educational and
portfolio demonstration purposes.

- Historical datasets may contain demographic bias.
- Model predictions may not generalise to other populations.
- Association rules do not establish causation.
- Clustering results depend on the selected features.
- Sentiment classification may struggle with sarcasm
  and contextual language.
- Predicted probabilities have not been independently
  calibrated for operational use.
- Classification results are based on a single held-out split.

The application should not be used to make consequential
decisions about individuals.

## Future Improvements

- Cross-validation and hyperparameter optimisation
- Explainable AI using SHAP and LIME
- Demographic fairness assessment
- Probability calibration
- Additional clustering algorithms
- Transformer-based sentiment classification
- Automated testing and continuous integration

## Author

**John Bernard Conteh**

Artificial Intelligence | Machine Learning |
Data Science | Software Engineering

Commonwealth Shared Scholar

MSc Artificial Intelligence,
University of Wolverhampton, United Kingdom

BSc (Hons) Physics

BSc (Hons) Software Engineering with Multimedia

[GitHub](https://github.com/JohnBernardConteh)

## Academic Background

This project builds on machine learning and data mining
work undertaken during my MSc Artificial Intelligence
programme.

It has been adapted into an interactive portfolio
application to demonstrate practical data science,
machine learning and software engineering skills.

## Data and Licensing

The original datasets are excluded from this repository.

Dataset ownership and redistribution rights remain
with their respective providers.

Any licence applied to this project's original source
code does not automatically apply to third-party datasets.