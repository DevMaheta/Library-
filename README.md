# Smart Customer Intelligence System

An AI-powered customer analytics and business intelligence application built with Python, Machine Learning, and Streamlit.

## Project Overview

The Smart Customer Intelligence System analyzes retail transaction data and helps businesses understand customer behaviour, identify customers at risk of leaving, forecast future sales, and recommend relevant products.

## Features

### 1. Customer Segmentation
- RFM (Recency, Frequency, Monetary) analysis.
- Customer classification into five business segments.
- K-Means clustering.
- Silhouette Score: 0.5754.

### 2. Customer Churn Prediction
- Logistic Regression and Random Forest models.
- Inactivity-based churn identification.
- Customer risk classification.
- Churn probability analysis.

**Best model:** Logistic Regression  
**ROC-AUC:** 0.7231  
**Recall at 0.25 threshold:** 0.8169

Note: Churn is defined using an inactivity-based proxy, not confirmed customer departures.

### 3. Sales Forecasting
- Monthly revenue analysis.
- Random Forest forecasting model.
- Time-based and seasonal features.
- Six-month future revenue predictions.

**Model evaluation:**
- MAE: 144,578.85
- RMSE: 187,565.04

Note: Forecasting uses only 24 full months of historical data, so predictions should be treated as experimental estimates.

### 4. Product Recommendation
- Item-based collaborative filtering.
- Customer-product interaction analysis.
- Product similarity calculations.
- Top-N product recommendations.

The item-based model outperformed the user-based and popularity baselines in the evaluated experiment.

### 5. Interactive Dashboard
- Built with Streamlit.
- CSV and Excel data upload interface.
- Interactive analytics and visualizations.
- Separate pages for each machine learning module.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Collaborative Filtering
- K-Means Clustering
- Logistic Regression
- Random Forest

## Dataset

This project uses the Online Retail II dataset.

The dataset contains retail transactions with information such as:
- Invoice
- Product description
- Quantity
- Invoice date
- Price
- Customer ID
- Country

The original dataset is not included in this repository.

## Project Structure

```text
smart-customer-intelligence-system/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── _cleaning.py
│   ├── _investigation.py
│   └── eda.py
│
├── models/
│   ├── churn_features.pkl
│   ├── churn_prediction_model.pkl
│   ├── churn_scaler.pkl
│   └── random_forest_forecasting.pk1
│
├── recommendation_service.py
├── rfm_with_clusters.csv
├── README.md
└── .gitignore
```

The large item recommendation model is excluded from the normal Git repository upload and must be supplied or regenerated separately before using that feature.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/DevMaheta/smart-customer-intelligence-system.git
```

### 2. Open the project directory

```bash
cd smart-customer-intelligence-system
```

### 3. Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn plotly joblib python-calamine openpyxl
```

### 4. Add the dataset

Place the Online Retail II Excel workbook inside:

```text
data/raw/online_retail.xlsx
```

### 5. Run the application

```bash
python -m streamlit run dashboard/app.py
```

## Learning Outcomes

Through this project, I developed practical experience in:

- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Feature engineering.
- Customer segmentation.
- Supervised machine learning.
- Time-series feature engineering and forecasting.
- Collaborative filtering.
- Model evaluation and deployment.
- Building interactive applications with Streamlit.

## Future Improvements

- Support for more retail datasets.
- Improved recommendation algorithms.
- Model performance optimization.
- More advanced forecasting techniques.
- Improved dashboard design and usability.

## Author

**Dev Maheta**

GitHub: https://github.com/DevMaheta

---

*This project was developed as a practical learning and portfolio project focused on applying Machine Learning to real-world retail business problems.*
---

## Application Screenshots

### 1. Dashboard Overview
![Dashboard Overview](screenshots/dashboard_overview.png)

### 2. Data Upload and Processing
![Data Upload](screenshots/data_upload.png)

### 3. Customer Segmentation
![Customer Segmentation](screenshots/customer_segmentation.png)

### 4. Customer Churn Prediction
![Churn Prediction](screenshots/churn_prediction.png)

### 5. Sales Revenue Forecasting
![Sales Forecasting](screenshots/sales_forecasting.png)

### 6. Product Recommendation
![Product Recommendation](screenshots/product_recommendation.png)

