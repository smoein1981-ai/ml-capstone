# Machine Learning Capstone Project

### End-to-End Machine Learning, Deep Learning, NLP, and Data Analytics Portfolio

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.x-blue?logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/MySQL-Database-blue?logo=mysql&logoColor=white](https://img.shields.io/badge/MySQL-Database-blue?logo=mysql\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Status-Completed-success](https://img.shields.io/badge/Status-Completed-success)" /> \</p>

---

## Project Overview

This repository presents an end-to-end Machine Learning Capstone Project covering data analysis, data preprocessing, traditional machine learning, deep learning, natural language processing, customer segmentation, and database integration.

The project focuses on two real-world datasets:

1. **Telco Customer Churn Prediction** – Analyzing customer behavior, identifying churn patterns, and comparing classification algorithms.
2. **IMDB Movie Review Sentiment Analysis** – Applying natural language processing and deep learning models to classify movie reviews as positive or negative.

The project also includes MySQL database integration, SQL-based business analysis, model evaluation, and experimental comparisons.

## Table of Contents

- [1. Telco Customer Churn](#1-telco-customer-churn)
- [2. IMDB Sentiment Analysis](#2-imdb-sentiment-analysis)
- [3. MySQL Database Integration](#3-mysql-database-integration)
- [4. Project Structure](#4-project-structure)
- [5. Technologies](#5-technologies)
- [6. Installation and Usage](#6-installation-and-usage)
- [7. Key Results](#7-key-results)
- [8. Conclusion](#8-conclusion)

---

## 1. Telco Customer Churn

### Project Objective

Analyze customer information, identify patterns associated with customer churn, and compare different classification algorithms to predict whether a customer is likely to leave the service.

### Dataset Overview

| Description      |                 Value |
| ---------------- | --------------------: |
| Original Records |                 7,043 |
| Input Features   |                    20 |
| Target Variable  |                 Churn |
| Target Type      | Binary Classification |

### Data Preprocessing

- Handled missing values in `TotalCharges`.
- Excluded `CustomerID` from model training.
- Prepared numerical and categorical features.
- Applied feature encoding and data preparation for machine learning algorithms.

### Machine Learning Models

Four classification algorithms were implemented and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Stochastic Gradient Descent (SGD) Classifier
- Neural Network using TensorFlow/Keras

### Classification Results

| Model               | Accuracy | Precision | Recall | F1-score |
| ------------------- | -------: | --------: | -----: | -------: |
| Logistic Regression |   0.8055 |    0.6572 | 0.5588 |   0.6040 |
| KNN                 |   0.7637 |    0.5527 | 0.5749 |   0.5636 |
| SGD Classifier      |   0.7850 |    0.6360 | 0.4439 |   0.5228 |
| Neural Network      |   0.7885 |    0.5979 | 0.6203 |   0.6089 |

**Best Overall Model: Logistic Regression**

Logistic Regression achieved the highest accuracy (0.8055), while the Neural Network achieved the highest F1-score (0.6089) among the four evaluated models.

### Customer Segmentation

K-Means clustering was applied to active customers to identify customer segments.

| Metric                | Result |
| --------------------- | -----: |
| Active Customers      |  5,174 |
| Selected Clusters     |      3 |
| Best Silhouette Score | 0.4769 |

The best silhouette score among the tested cluster counts was 0.4769, obtained with K = 3.

### Telco Data Analysis and Visualizations

The following visualizations summarize customer churn patterns, customer segmentation, and model evaluation.

**Customer Churn Analysis**

![Churn Distribution](docs/images/telco/churn_distribution.png)

![Churn Rate by Contract](docs/images/telco/churn_rate_by_contract.png)



**Customer Segmentation**


![Customer Clusters](docs/images/telco/customer_clusters.png)

![K-Means Silhouette Score](docs/images/telco/kmeans_silhouette.png)


**Classification Evaluation**


![Logistic Regression Confusion Matrix](docs/images/telco/logistic_regression_confusion_matrix.png)
---

## 2. IMDB Sentiment Analysis

### Project Objective

Develop deep learning models to classify movie reviews as positive or negative using the IMDB movie review dataset.

### Dataset Overview

| Description       |               Value |
| ----------------- | ------------------: |
| Original Records  |              50,000 |
| Final Records     |              49,582 |
| Sentiment Classes | Positive / Negative |
| Duplicate Reviews |             Removed |

### Data Preprocessing

- Removed duplicate reviews.
- Prepared text data for model training.
- Applied text preprocessing and tokenization.
- Converted text into numerical sequences.
- Prepared training and testing datasets.

### Deep Learning Models

Three neural network architectures were implemented and compared:

- Dense Neural Network
- Long Short-Term Memory (LSTM)
- One-Dimensional Convolutional Neural Network (1D CNN)

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
| ----- | -------: | --------: | -----: | -------: |
| Dense |   0.8715 |    0.8814 | 0.8598 |   0.8704 |
| LSTM  |   0.8721 |    0.8551 | 0.8973 |   0.8757 |
| CNN   |   0.8937 |    0.8955 | 0.8923 |   0.8939 |

**Best Overall Model: 1D CNN**

The CNN model achieved the highest accuracy (0.8937) and F1-score (0.8939) among the three evaluated architectures.

### Additional Experiments

Additional experiments investigated:

- Neural network depth
- Dropout rates
- Padding lengths
- Model performance under different configurations

### IMDB Sentiment Analysis Visualizations

The following visualizations illustrate sentiment distribution and review text patterns.

**Sentiment Distribution and Text Analysis**



![IMDB Sentiment Distribution](docs/images/imdb/imdb_sentiment_distribution.png)

![Positive Reviews Word Cloud](docs/images/imdb/imdb_positive_wordcloud.png)

![Negative Reviews Word Cloud](docs/images/imdb/imdb_negative_wordcloud.png)



### Model Comparison and Evaluation

![IMDB Model Comparison](imdb_reviews/results/imdb_model_comparison.png)

![IMDB Confusion Matrices](imdb_reviews/results/imdb_confusion_matrices.png)



### Deep Learning Model Performance

The following plots show the training accuracy and loss of the Dense, LSTM, and CNN models.
![CNN Accuracy](docs/images/imdb/cnn_accuracy.png)

![CNN Loss](docs/images/imdb/cnn_loss.png)

![LSTM Accuracy](docs/images/imdb/lstm_accuracy.png)

![LSTM Loss](docs/images/imdb/lstm_loss.png)

![Dense Accuracy](docs/images/imdb/dense_accuracy.png)

![Dense Loss](docs/images/imdb/dense_loss.png)
**CNN**





**LSTM**





**Dense Neural Network**





### Additional Learning Curves

![IMDB Learning Curves Accuracy](imdb_reviews/results/imdb_learning_curves_accuracy.png)

![IMDB Learning Curves Loss](imdb_reviews/results/imdb_learning_curves_loss.png)



---

## 3. MySQL Database Integration

A MySQL database named `ml_capstone` was created to store and analyze Telco customer information.

### Database Overview

| Description   |                   Value |
| ------------- | ----------------------: |
| Database Name |           `ml_capstone` |
| Main Table    | `telco_customers_final` |
| Records       |                   7,043 |
| Columns       |                      21 |

### SQL Analysis

SQL queries were developed to investigate:

- Customer churn distribution
- Churn rate by contract type
- Average monthly charges
- Customers with the longest tenure
- Payment method distribution

### Python and MySQL Integration

Python was connected to MySQL using SQLAlchemy and the MySQL Connector/Python driver.

The data was retrieved from the `telco_customers_final` table and loaded into a Pandas DataFrame for further analysis.

A dedicated read-only database user was used to retrieve the data, and the password was requested securely at runtime.

The final dataset was verified to contain 7,043 records, 21 columns, and no missing values.

Detailed SQL queries, results, and analysis are available in:

`reports/mysql_analysis.md`

---

## 4. Project Structure

```text
ml-capstone/
│
├── data/
│   └── telco_churn/
│
├── docs/
│   └── images/
│       ├── telco/
│       └── imdb/
│
├── figures/
│
├── imdb_reviews/
│   ├── results/
│   ├── 01_imdb_eda.py
│   ├── 02_imdb_text_analysis.py
│   ├── 03_imdb_preprocessing.py
│   ├── 04_imdb_tokenization.py
│   ├── 05_imdb_dense_model.py
│   ├── 06_imdb_lstm_model.py
│   ├── 07_imdb_cnn_model.py
│   ├── 08_imdb_model_comparison.py
│   ├── 09_imdb_parameter_experiments.py
│   └── 10_imdb_learning_curves.py
│
├── reports/
│   └── mysql_analysis.md
│
├── 01_telco_eda.py
├── 02_telco_preprocessing.py
├── 03_telco_encoding.py
├── 04_telco_knn.py
├── 04_telco_logistic_regression.py
├── 05_telco_sgd.py
├── 06_telco_neural_network.py
├── 07_telco_clustering.py
├── 12_mysql_read_pandas.py
│
├── check_telco_csv.py
├── connect_mysql.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. Technologies

### Programming and Data Analysis

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

### Machine Learning and Deep Learning

- Scikit-learn
- TensorFlow
- Keras

### Database Management

- MySQL
- SQL
- SQLAlchemy
- MySQL Connector/Python

### Development Tools

- Git
- GitHub
- PyCharm

---

## 6. Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/smoein1981-ai/ml-capstone.git
```

### 2. Navigate to the Project Directory

```bash
cd ml-capstone
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Project

Run the Python scripts in the appropriate order according to each project workflow.

For MySQL-related scripts, make sure that:

- MySQL Server is installed and running.
- The `ml_capstone` database is available.
- Database connection settings are configured locally.
- Required database permissions are configured.

**Important:** Do not commit database passwords or other sensitive credentials to GitHub.

---

## 7. Key Results

| Project        | Best Model          | Accuracy | F1-score |
| -------------- | ------------------- | -------: | -------: |
| Telco Churn    | Logistic Regression |   0.8055 |   0.6040 |
| IMDB Sentiment | CNN                 |   0.8937 |   0.8939 |

The results demonstrate the application and comparison of multiple machine learning and deep learning approaches across two different prediction tasks.

---

## 8. Conclusion

This capstone project demonstrates a practical machine learning workflow, covering the main stages of a data science project:

- Exploratory Data Analysis (EDA)
- Data Cleaning and Preprocessing
- Feature Encoding
- Machine Learning Classification
- Deep Learning
- Natural Language Processing
- Customer Segmentation
- Model Evaluation and Comparison
- SQL-Based Data Analysis
- Python and MySQL Integration

The project provides practical experience in applying machine learning and data analysis techniques to structured customer data and unstructured text data.

---

\<p align="center">
&#x20; \*\*Machine Learning Capstone Project\*\*

*Learning, Experimenting, Analyzing, and Building with AI.*

\</p>
