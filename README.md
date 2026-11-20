# Machine Learning Capstone Project



## Project Overview



This project implements a machine learning workflow using two datasets:



1. Telco Customer Churn Prediction

2. IMDB Movie Review Sentiment Analysis



It also includes MySQL database integration, SQL queries, exploratory data analysis, model evaluation, and customer segmentation.



## 1. Telco Customer Churn



**Dataset:** Telco Customer Churn



- Original records: 7,043

- Features: 20 input features and 1 target column

- Target: Churn

- Missing values in TotalCharges were handled during preprocessing.

- CustomerID was excluded from model training.



### Models



- Logistic Regression

- K-Nearest Neighbors (KNN)

- SGD Classifier

- Neural Network using TensorFlow/Keras



### Classification Results



| Model | Accuracy | Precision | Recall | F1-score |

|---|---:|---:|---:|---:|

| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 |

| KNN | 0.7637 | 0.5527 | 0.5749 | 0.5636 |

| SGD Classifier | 0.7850 | 0.6360 | 0.4439 | 0.5228 |

| Neural Network | 0.7892 | 0.6323 | 0.4920 | 0.5534 |



Logistic Regression achieved the best overall results among these four models based on accuracy and F1-score.



### Customer Clustering



K-Means clustering was applied to active customers.



- Active customers: 5,174

- Selected number of clusters: 3

- Best silhouette score among tested values of K: 0.4769



## 2. IMDB Sentiment Analysis



**Dataset:** IMDB Movie Reviews



- Original records: 50,000

- Sentiments: Positive and Negative

- Duplicate records were removed during preprocessing.

- Final records: 49,582



### Models



- Dense Neural Network

- LSTM

- 1D CNN



### Model Comparison



| Model | Accuracy | Precision | Recall | F1-score |

|---|---:|---:|---:|---:|

| Dense | 0.8715 | 0.8814 | 0.8598 | 0.8704 |

| LSTM | 0.8721 | 0.8551 | 0.8973 | 0.8757 |

| CNN | 0.8937 | 0.8955 | 0.8923 | 0.8939 |



The CNN model achieved the highest accuracy and F1-score among the three models.



Additional experiments examined model depth, dropout rates, and padding lengths.



## 3. MySQL Database Integration



A MySQL database named `ml_capstone` was created.



Main table:



`telco_customers_final`



- Records: 7,043

- Columns: 21



SQL queries were used to analyze:



- Customer churn distribution

- Churn rate by contract type

- Average monthly charges

- Customers with the longest tenure

- Payment method distribution



Python was connected to MySQL using `mysql.connector`, and data was loaded into Pandas for further analysis.



Detailed results are available in `reports/mysql_analysis.md`.



## 4. Project Structure



- `data/`: Dataset and SQL files

- `figures/`: Telco analysis and clustering visualizations

- `imdb_reviews/`: IMDB scripts and experiment results

- `reports/`: Project analysis reports

- Root Python files: Telco machine learning and MySQL scripts



## 5. Technologies



- Python

- Pandas

- NumPy

- Matplotlib

- Scikit-learn

- TensorFlow / Keras

- MySQL

- Git and GitHub



## 6. How to Run



1. Clone the repository.

2. Install the required Python packages:



&#x20;  `pip install -r requirements.txt`



3. Run the Python scripts in the appropriate order.

4. For MySQL scripts, configure a local MySQL server and create the `ml_capstone` database.



Note: Dataset files, processed data, virtual environments, and trained model files are excluded from the repository where appropriate.



## 7. Conclusion



This project demonstrates an end-to-end machine learning workflow, including data exploration, preprocessing, classification, clustering, deep learning, model comparison, SQL analysis, and Python-MySQL integration.

