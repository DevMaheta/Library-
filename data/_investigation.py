import pandas as pd
import os
import joblib 
from pathlib import Path
file_path=r"C:/aiml/smartcustomerintelligence/data/raw/online_retail.xlsx"
df=pd.read_excel(file_path, engine="calamine", sheet_name="Year 2010-2011")


# ============================================================
# SMART CUSTOMER INTELLIGENCE SYSTEM
# Module 1: Customer Analytics and RFM Segmentation
# ============================================================

# import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# STEP 1: LOAD THE DATASET
# ============================================================


df1 = pd.read_excel(
    file_path,
    sheet_name="Year 2009-2010"
)

df2 = pd.read_excel(
    file_path,
    sheet_name="Year 2010-2011"
)

# print("Sheet 1 Shape:", df1.shape)
# print("Sheet 2 Shape:", df2.shape)

# ============================================================
# STEP 2: COMBINE BOTH SHEETS
# ============================================================

df = pd.concat([df1, df2], ignore_index=True)

# print("\nCombined Dataset Shape:", df.shape)
# print(df.head())

# ============================================================
# STEP 3: INVESTIGATE THE DATA
# ============================================================

# print("\nColumn Names:")
# print(df.columns.tolist())

# print("\nData Types:")
# print(df.dtypes)

# print("\nMissing Values:")
# print(df.isnull().sum())

# print("\nDuplicate Rows:")
# print(df.duplicated().sum())

# print("\nStatistical Summary:")
# print(df.describe())

# ============================================================
# STEP 4: REMOVE EXACT DUPLICATES
# ============================================================

df_clean = df.drop_duplicates().copy()

# print("\nOriginal Rows:", len(df))
# print("Cleaned Rows:", len(df_clean))
# print("Removed Rows:", len(df) - len(df_clean))
# print("Remaining Duplicates:", df_clean.duplicated().sum())

# ============================================================
# STEP 5: INVESTIGATE MISSING CUSTOMER IDs
# ============================================================

missing_customer = df_clean[
    df_clean["Customer ID"].isnull()
]

# print("\nMissing Customer IDs:", len(missing_customer))

# print("\nMissing Customer Quantity Summary:")
# print(missing_customer["Quantity"].describe())

# print("\nCountries with Missing Customer IDs:")
# print(missing_customer["Country"].value_counts().head(10))

# ============================================================
# STEP 6: CREATE SEPARATE DATASETS
# ============================================================

# Keep all transactions for sales analysis
sales_df = df_clean.copy()

# Keep only transactions with known customer IDs
customer_df = df_clean.dropna(
    subset=["Customer ID"]
).copy()

# print("\nSales Dataset Shape:", sales_df.shape)
# print("Customer Dataset Shape:", customer_df.shape)


# ============================================================
# STEP 6.1: PREPARE RECOMMENDATION DATASET
# ============================================================

# Keep genuine customer purchases for recommendation system
recommendation_df = customer_df[
    (customer_df["Quantity"] > 0) &
    (customer_df["Price"] > 0)
].copy()

# Ensure InvoiceDate is in datetime format
recommendation_df["InvoiceDate"] = pd.to_datetime(
    recommendation_df["InvoiceDate"]
)

# print("\nRecommendation Dataset Shape:", recommendation_df.shape)
# print(recommendation_df.head())


# ============================================================
# STEP 7: INVESTIGATE RETURNS AND CANCELLATIONS
# ============================================================

negative_qty = sales_df[
    sales_df["Quantity"] < 0
]

negative_prices = sales_df[
    sales_df["Price"] < 0
]

cancelled = sales_df[
    sales_df["Invoice"].astype(str).str.startswith("C")
]

positive_qty = sales_df[
    sales_df["Quantity"] > 0
]

# print("\nNegative Quantity Rows:", len(negative_qty))
# print("Negative Price Rows:", len(negative_prices))
# print("Cancelled Invoice Rows:", len(cancelled))
# print("Positive Quantity Rows:", len(positive_qty))

# ============================================================
# STEP 8: CALCULATE REVENUE
# ============================================================

revenue_df = sales_df.copy()

revenue_df["Revenue"] = (
    revenue_df["Quantity"] * revenue_df["Price"]
)

# print("\nTotal Net Revenue:")
# print(revenue_df["Revenue"].sum())

# print("\nAverage Revenue Per Transaction Line:")
# print(revenue_df["Revenue"].mean())

# ============================================================
# STEP 9: COMPARE SALES AND RETURNS
# ============================================================

total_revenue = revenue_df["Revenue"].sum()

sales_only = revenue_df[
    revenue_df["Quantity"] > 0
]

sales_revenue = sales_only["Revenue"].sum()

return_revenue = revenue_df[
    revenue_df["Quantity"] < 0
]["Revenue"].sum()

# print("\nTotal Net Revenue:", total_revenue)
# print("Sales Revenue:", sales_revenue)
# print("Return Revenue:", return_revenue)

# ============================================================
# STEP 10: MONTHLY SALES ANALYSIS
# ============================================================

monthly_df = revenue_df[
    revenue_df["Quantity"] > 0
].copy()

monthly_df["YearMonth"] = (
    monthly_df["InvoiceDate"].dt.to_period("M")
)

monthly_sales = monthly_df.groupby(
    "YearMonth"
)["Revenue"].sum()

# print("\nMonthly Sales:")
# print(monthly_sales)

# print("\nTop 5 Months:")
# print(monthly_sales.sort_values(ascending=False).head(5))

# print("\nLowest 5 Months:")
# print(monthly_sales.sort_values().head(5))

# plt.figure(figsize=(14, 6))

# monthly_sales.plot(kind="line", marker="o")

# plt.title("Monthly Sales Revenue")
# plt.xlabel("Year and Month")
# plt.ylabel("Revenue (£)")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# ============================================================
# STEP 11: PREPARE RFM DATASET
# ============================================================

rfm_df = customer_df.copy()

rfm_df["Revenue"] = (
    rfm_df["Quantity"] * rfm_df["Price"]
)

# Keep positive purchases only
rfm_df = rfm_df[
    (rfm_df["Quantity"] > 0) &
    (rfm_df["Price"] > 0)
].copy()

# print("\nRFM Dataset Shape:", rfm_df.shape)

# ============================================================
# STEP 12: CALCULATE RFM METRICS
# ============================================================

# One day after the last transaction in the dataset
snapshot_date = (
    rfm_df["InvoiceDate"].max() +
    pd.Timedelta(days=1)
)

rfm = rfm_df.groupby("Customer ID").agg({

    "InvoiceDate": lambda x: (
        snapshot_date - x.max()
    ).days,

    "Invoice": "nunique",

    "Revenue": "sum"

})

rfm.rename(columns={

    "InvoiceDate": "Recency",
    "Invoice": "Frequency",
    "Revenue": "Monetary"

}, inplace=True)

# print("\nRFM Dataset:")
# print(rfm.head(10))

# print("\nRFM Shape:", rfm.shape)

# print("\nRFM Summary:")
# print(rfm.describe())

# ============================================================
# STEP 13: RFM SCORING
# ============================================================

# Recency: lower days = better score
rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    q=5,
    labels=[5, 4, 3, 2, 1]
)

# Frequency: higher invoices = better score
rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    q=5,
    labels=[1, 2, 3, 4, 5]
)

# Monetary: higher spending = better score
rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    q=5,
    labels=[1, 2, 3, 4, 5]
)

# Combined score
rfm["RFM_Score"] = (
    rfm["R_Score"].astype(int) +
    rfm["F_Score"].astype(int) +
    rfm["M_Score"].astype(int)
)

# print("\nRFM Scores:")
# print(rfm.head(10))

# ============================================================
# STEP 14: CUSTOMER SEGMENTATION
# ============================================================

def segment_customer(row):

    if row["RFM_Score"] >= 13:
        return "Champion Customer"

    elif row["RFM_Score"] >= 10:
        return "Loyal Customer"

    elif row["RFM_Score"] >= 7:
        return "Potential Customer"

    elif row["RFM_Score"] >= 5:
        return "At Risk"

    else:
        return "Customer Lost"


rfm["Segment"] = rfm.apply(
    segment_customer,
    axis=1
)

# print("\nCustomer Segment Counts:")
# print(rfm["Segment"].value_counts())

# ============================================================
# STEP 15: VISUALIZE CUSTOMER SEGMENTS
# ============================================================

segment_counts = rfm["Segment"].value_counts()

# plt.figure(figsize=(10, 6))

# sns.barplot(
#     x=segment_counts.index,
#     y=segment_counts.values
# )

# plt.title("Customer Segmentation Analysis")
# plt.xlabel("Customer Segment")
# plt.ylabel("Number of Customers")
# plt.xticks(rotation=30)

# plt.tight_layout()
# plt.show()

# ============================================================
# STEP 16: CUSTOMER SEGMENT PERCENTAGES
# ============================================================

segment_percentage = (
    rfm["Segment"].value_counts(normalize=True) * 100
)

segment_summary = pd.DataFrame({

    "Customers": segment_counts,

    "Percentage": segment_percentage.round(2)

})

# print("\nCustomer Segment Distribution:")
# print(segment_summary)

# Pie Chart
# plt.figure(figsize=(9, 7))

# plt.pie(
#     segment_summary["Customers"],
#     labels=segment_summary.index,
#     autopct="%1.1f%%",
#     startangle=90
# )

# plt.title("Customer Segment Distribution")
# plt.show()

# ============================================================
# STEP 17: REVENUE BY CUSTOMER SEGMENT
# ============================================================

segment_revenue = rfm.groupby(
    "Segment"
)["Monetary"].sum()

# print("\nRevenue by Customer Segment:")
# print(
#     segment_revenue.sort_values(
#         ascending=False
#     )
# )

# plt.figure(figsize=(10, 6))

# revenue_sorted = segment_revenue.sort_values(
#     ascending=False
# )

# sns.barplot(
#     x=revenue_sorted.index,
#     y=revenue_sorted.values
# )

# plt.title("Revenue Generated by Customer Segment")
# plt.xlabel("Customer Segment")
# plt.ylabel("Total Revenue (£)")
# plt.xticks(rotation=30)

# plt.tight_layout()
# plt.show()

# ============================================================
# STEP 18: CUSTOMER SEGMENT ANALYSIS
# ============================================================

segment_analysis = rfm.groupby("Segment").agg({

    "Monetary": ["sum", "mean"],

    "Frequency": "mean",

    "Recency": "mean"

})

segment_analysis.columns = [

    "Total_Revenue",
    "Average_Spending",
    "Average_Frequency",
    "Average_Recency"

]

# print("\nDetailed Segment Analysis:")

# print(
#     segment_analysis.sort_values(
#         "Average_Spending",
#         ascending=False
#     ).round(2)
# )

# ============================================================
# STEP 19: CUSTOMER INTELLIGENCE REPORT
# ============================================================

# print("\n========== CUSTOMER INTELLIGENCE REPORT ==========")

# print("\nTotal Customers:", len(rfm))

# print("\nCustomer Segments:")
# print(rfm["Segment"].value_counts())

# print("\nRevenue by Segment:")
# print(
#     rfm.groupby("Segment")["Monetary"]
#     .sum()
#     .sort_values(ascending=False)
#     .round(2)
# )

# print("\nAverage Customer Spending:")
# print(
#     rfm.groupby("Segment")["Monetary"]
#     .mean()
#     .sort_values(ascending=False)
#     .round(2)
# )

# print("\nAverage Purchase Frequency:")
# print(
#     rfm.groupby("Segment")["Frequency"]
#     .mean()
#     .sort_values(ascending=False)
#     .round(2)
# )

# print("\n========== REPORT COMPLETED ==========")

# ============================================================
# STEP 20: PREPARE DATA FOR K-MEANS CLUSTERING
# ============================================================

# import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# STEP 1: Select only required columns
X = rfm[["Recency", "Frequency", "Monetary"]]

# STEP 2: Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Train K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(X_scaled)

# STEP 4: Analyze clusters
cluster_analysis = rfm.groupby("Cluster").agg(
    Recency_Mean=("Recency", "mean"),
    Recency_Median=("Recency", "median"),
    Frequency_Mean=("Frequency", "mean"),
    Frequency_Median=("Frequency", "median"),
    Monetary_Mean=("Monetary", "mean"),
    Monetary_Median=("Monetary", "median"),
    Customers=("Cluster", "size")
).round(2)

# print("\n========== CLUSTER ANALYSIS ==========")
# print(cluster_analysis)

# STEP 5: Save results
rfm.to_csv("rfm_with_clusters.csv", index=True)

# print("\nCluster analysis completed!")
# print("Results saved successfully!")

#recency VS fREQUENCY
# import matplotlib.pyplot as plt
# import seaborn as sns
# plt.figure(figsize=(10,6))
# sns.scatterplot(
#     data=rfm,
#     x="Recency",
#     y="Frequency",
#     hue="Cluster",
#     palette="viridis",
#     s=40
# )
# plt.title("Customer cluster : Recency vs Frequency")
# plt.xlabel("Recency(Days)")
# plt.ylabel("Frequency(Number of orders)")
# plt.legend(title="Cluster")
# plt.show()

#Frequency vs Monetary
# import matplotlib.pyplot as plt
# import seaborn as sns
# plt.figure(figsize=(10,6))
# sns.scatterplot(
#     data=rfm,
#     x="Frequency",
#     y="Monetary",
#     hue="Cluster",
#     palette="viridis",
#     s=40
# )
# plt.title("Customer cluster : Frequency vs Monetary")
# plt.xlabel("Frequency")
# plt.ylabel("Monitary $")
# plt.legend(title="Cluster")
# plt.show()

#Recency vs monetary
# import matplotlib.pyplot as plt
# import seaborn as sns
# plt.figure(figsize=(10,6))
# sns.scatterplot(
#     data=rfm,
#     x="Recency",
#     y="Monetary",
#     hue="Cluster",
#     palette="viridis",
#     s=40
# )
# plt.title("Customer cluster : Recency vs Monetary")
# plt.xlabel("Recency(Days)")
# plt.ylabel("Monetary($)")
# plt.legend(title="Cluster")
# plt.show()


#the elbow mwthod
# import matplotlib.pyplot as plt
# inertia_values=[]
# k_values=range(1,11)
# for k in k_values:
#     model=KMeans(n_clusters=k,random_state=42,n_init=10)
#     model.fit(X_scaled)
#     inertia_values.append(model.inertia_)

#plot elbow graph
# plt.figure(figsize=(9,5))
# plt.plot(k_values,inertia_values,marker="o")
# plt.title("Elbow method for optimal K")
# plt.ylabel("Inertia")
# plt.xlabel("number of clusters(K)")
# plt.xticks(k_values)
# plt.grid(True)
# plt.show()


#The Silhouette Score measures:
# - How close a customer is to its own cluster.
# - How far that customer is from other clusters.
# Score range:
# Score	Interpretation
# Close to +1	Well-separated clusters
# Around 0	Clusters overlap
# Negative	Some customers may be assigned to the wrong cluster

from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
#train k means with 3 clusters
kmeans=KMeans(n_clusters=3,random_state=42,n_init=10)
cluster_labels=kmeans.fit_predict(X_scaled)
#Calaculate silhoutte score
score=silhouette_score(X_scaled,cluster_labels,sample_size=2000,random_state=42)
# print("Silhoute score: ",round(score,4))



#===============CUSTOMER CHURN PREDICTION===================
#Find the latest transaction date
latest_date=rfm_df["InvoiceDate"].max()
#Define prediction cutoff
cutoff_date=latest_date-pd.Timedelta(days=90)
#Define observation starts
observation_start=cutoff_date-pd.Timedelta(days=180)
# print("Latest transaction date:",latest_date)
# print("Observation start: ",observation_start)
# print("Prediction cutoff: ",cutoff_date)
# print("\ Churn prediction timedelta prepared")

#observation period=180days
observation_df=rfm_df[
    (rfm_df["InvoiceDate"] >= observation_start) & (rfm_df["InvoiceDate"] < cutoff_date)  
].copy()

#prediction period:following 90 days
prediction_df=rfm_df[
    (rfm_df["InvoiceDate"] >= cutoff_date) & (rfm_df["InvoiceDate"] <= latest_date)  
].copy()

# print("Observation Dataset: ",observation_df.shape)
# print("Prediction Dataset: ",prediction_df.shape)
# print("Observation Customers: ",observation_df["Customer ID"].nunique())
# print("Prediction Dataset: ",prediction_df["Customer ID"].nunique())

#Count purchases by each customer in prediction period
future_purchases=prediction_df.groupby("Customer ID")["Invoice"].nunique()
#create churn dataset using observation customers
churn_df=pd.DataFrame(index=observation_df["Customer ID"].unique())
#add future purchase count
churn_df["Future_Purchases"]=(churn_df.index.map(future_purchases).fillna(0))
#Create churn labels
churn_df["Churn"]=(churn_df["Future_Purchases"] == 0).astype(int)
# print("\n Churn Dataset: ")
# print(churn_df.head(10))
# print("\n Churn Distribution: ")
# print(churn_df["Churn"].value_counts())
# print("\n Churn Percentages: ")
# print((churn_df["Churn"].value_counts(normalize=True)*100).round(2))


# Calculate revenue
observation_df = observation_df.copy()

observation_df["Revenue"] = (
    observation_df["Quantity"] * observation_df["Price"]
)

# Keep genuine purchases
observation_df = observation_df[
    (observation_df["Quantity"] > 0) &
    (observation_df["Price"] > 0)
].copy()

# Create customer features
churn_features = observation_df.groupby(
    "Customer ID"
).agg(
    Last_Purchase=("InvoiceDate", "max"),
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum")
)

# Calculate Recency
churn_features["Recency"] = (
    cutoff_date - churn_features["Last_Purchase"]
).dt.days

# Calculate average order value
churn_features["Average_Order_Value"] = (
    churn_features["Monetary"] /
    churn_features["Frequency"]
)

# print("\nCustomer Features:")
# print(churn_features.head())

# print("\nFeature Dataset Shape:")
# print(churn_features.shape)

#combine customer and churn labels
churn_data=churn_features.join(churn_df[["Churn"]])
#Remove last purchase because it is a date ,
# not one of our selected model features 
churn_data=churn_data.drop(columns=["Last_Purchase"])
#Check dataset
# print("\n Final churn dataset")
# print(churn_data.head())
# print("\n Dataset Shape:")
# print(churn_data.shape)
# print("\n Mising values:")
# print(churn_data.isnull().sum())
# print(churn_data["Churn"].value_counts())
from sklearn.model_selection import train_test_split
#Input features
x=churn_data[["Recency","Frequency","Monetary","Average_Order_Value"]]
#target variable
y=churn_data["Churn"]
#split the dataset 
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=42,stratify=y)
# print("Training Features: ",x_train.shape)
# print("Testing features: ",x_test.shape)
# print("\n Training target: ")
# print(y_train.value_counts())
# print("\n Testing targets: ")
# print(y_test.value_counts())

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
#scale the feature
scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)

#create logistic regression model 
model=LogisticRegression(max_iter=1000,random_state=42)
#train the model
model.fit(x_train_scaled,y_train)
# print("Logistic regression model trained Successful")
# ============================================================
# SAVE CHURN PREDICTION MODEL
# ============================================================

# Get project directory
project_dir = Path(__file__).resolve().parent

# Create models folder if it doesn't exist
models_dir = project_dir / "models"
# models_dir.mkdir(parents=True, exist_ok=True)

# # Save Logistic Regression model
# joblib.dump(
#     model,
#     models_dir / "churn_prediction_model.pkl"
# )

# # Save StandardScaler
# joblib.dump(
#     scaler,
#     models_dir / "churn_scaler.pkl"
# )

# # Save feature names and their order
# joblib.dump(
#     list(x.columns),
#     models_dir / "churn_features.pkl"
# )

# print("\nChurn model saved successfully!")
# print("Model loaded successfully:", models_dir / "churn_prediction_model.pkl")
# print("Scaler loaded successfully:", models_dir / "churn_scaler.pkl")
# print("Features:", models_dir / "churn_features.pkl")
print("\n========== MODEL SAVE CHECK ==========")

print("Project directory:", project_dir)
print("Models directory:", models_dir)

print("Folder exists:", models_dir.exists())

for file in models_dir.iterdir():
    print("Found:", file.name)

print("Churn model exists:",
      (models_dir / "churn_prediction_model.pkl").exists())

print("Scaler exists:",
      (models_dir / "churn_scaler.pkl").exists())

print("Features exist:",
      (models_dir / "churn_features.pkl").exists())

#predict churn for testing customers
y_pred=model.predict(x_test_scaled)
# print("Actual Churn Values: ")
# print(y_test.head(10).values)
# print("\nPridected churn values: ")
# print(y_pred[:10])
# from sklearn.metrics import accuracy_score
# accuracy=accuracy_score(y_test,y_pred)
# print("Model Accuracy: ",round(accuracy * 100,2),"%")


#CONFUSION METRix
# from sklearn.metrics import confusion_matrix
# import seaborn as sns
# import matplotlib.pyplot as plt
# cm=confusion_matrix(y_test,y_pred)
# print("Confusion metrix: ")
# print(cm)
# plt.figure(figsize=(7,5))
# sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["Active","Churned"],yticklabels=["Active","Churned"])
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.title("Customer churn confusion matrix")
# plt.show()

from sklearn.metrics import precision_score,recall_score,f1_score,classification_report
precision=precision_score(y_test,y_pred)
recall=recall_score(y_test,y_pred)
f1=f1_score(y_test,y_pred)
# print("Precision:  ",round(precision,4))
# print("Recall:",round(recall,4))
# print("F1 score: ",round(f1,4))
# print("\n Complete classification report: ")
# print(classification_report(y_test,y_pred))

#Train random forest classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report

#CREATE RANDOM FOREST MODEL
rf_model=RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced",n_jobs=1)
#train using original,unscaled features 
rf_model.fit(x_train,y_train)
#make predictions
rf_pred=rf_model.predict(x_test)
#Evaluate model
# print("Random Forest Result")
# print("-------------------------")
# print("Accuracy:",round(accuracy_score(y_test,rf_pred),4))
# print("Precision:",round(precision_score(y_test,rf_pred),4))
# print("Recall:",round(recall_score(y_test,rf_pred),4))
# print("F! Score: ",round(f1_score(y_test,rf_pred),4))
# print("\n Clasification Report: ")
# print(classification_report(y_test,rf_pred))

import matplotlib.pyplot as plt
# Check feature importance
# Now let's discover which customer behaviour has the most influence on Random Forest's predictions.
feature_importance=pd.DataFrame({
    "Feature":x_train.columns,
    "Importance":rf_model.feature_importances_
})
feature_importance=feature_importance.sort_values(by="Importance",ascending=False)
# print(feature_importance)

# plt.figure(figsize=(8,5))
# sns.barplot(data=feature_importance,x="Importance",y="Feature")
# plt.title("Customer churn - Feature Importance")
# # plt.show()

#Compare the two models visually
# model_comparison=pd.DataFrame({
#     "Model":["Logistick Regression","Random Forest"],
#     "Accuracy":[0.6703,0.6129],
#     "Precision":[0.60,0.4932],
#     "Recall":[0.4085,0.507],
#     "F1 Score":[0.49,0.50]
# })
# print(model_comparison)

# - Probability 0.80 → predict churn (1).
# - Probability 0.60 → predict churn (1).
# - Probability 0.30 → predict active (0)
# But what if we reduce the threshold to 0.35?
rf_probability=rf_model.predict_proba(x_test)[:,1]
# rf_pred_35=(rf_probability >= 0.35).astype(int)
# print("Threshold: 0.35")
# print("Accuracy: ",accuracy_score(y_test,rf_pred_35))
# print("Precision: ",precision_score(y_test,rf_pred_35))
# print("Recall: ",recall_score(y_test,rf_pred_35))
# print("f1 Score: ",f1_score(y_test,rf_pred_35))
rf_pred_25=(rf_probability >= 0.25).astype(int)
# print("Threshold: 0.25")
# print("Accuracy: ",accuracy_score(y_test,rf_pred_25))
# print("Precision: ",precision_score(y_test,rf_pred_25))
# print("Recall: ",recall_score(y_test,rf_pred_25))
# print("f1 Score: ",f1_score(y_test,rf_pred_25))


#Calculate confusion metrix
# from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
# cm=confusion_matrix(y_test,rf_pred_25)
# print(cm)
# display=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Active","Churned"])
# display.plot()
# plt.title("Random Forest - Confusion Matrix (Threshold 0.25)")
# plt.show()

# ROC-AUC, which evaluates how well a model separates the two classes across different thresholds.
from sklearn .metrics import roc_auc_score,roc_curve
rf_auc=roc_auc_score(y_test,rf_probability)
# print("Random Forest ROC-AUC: ",round(rf_auc,4))
# fpr,tpr,thresholds=roc_curve(y_test,rf_probability)
# plt.figure(figsize=(7,5))
# plt.plot(fpr,tpr,label=f"Random Forest AUC={rf_auc:3f}")
# plt.plot([0,1],[0,1],linestyle="--")
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive rate ")
# plt.title("ROC Curve - Random Forest")
# plt.legend()
# plt.show()

#compare roc auc 
from sklearn.metrics import roc_auc_score
lr_probability=model.predict_proba(x_test_scaled)[:,1]
lr_auc=roc_auc_score(y_test,lr_probability)
# print("Logistick Regression AUC: ",round(lr_auc,4))
# print("Random Forest AUC: ",round(rf_auc,4))


######## SALES FORCASTING
# print("sales_df available:","sales_df" in globals())
# print("rfm_df available:","rfm_df" in globals())
# print("customer_df available","customer_df" in globals())
# print("Sales dataset shape: ",sales_df.shape)
# print("\nColumns:")
# print(sales_df.columns.tolist())
# print("\nFirst 5 rows:")
# print(sales_df.head())
# print("\nData Types: ")
# print(sales_df.dtypes)

#create a copy
sales_forecast_df=sales_df.copy()
#keep genuine sales only
sales_forecast_df=sales_forecast_df[
    (sales_forecast_df["Quantity"] > 0) &
    (sales_forecast_df["Price"] > 0)
].copy()

#calculate revenue
sales_forecast_df["Revenue"]=(
    sales_forecast_df["Quantity"] * 
    sales_forecast_df["Price"]
)
#extract month
sales_forecast_df["Month"]=(
    sales_forecast_df["InvoiceDate"].dt.to_period("M")
)
#Calculate monthly revenue
monthly_sales=sales_forecast_df.groupby("Month")["Revenue"].sum().reset_index()
# print("Monthly sales Dataset: ")
# print(monthly_sales)
# print("\nDataset shape: ",monthly_sales.shape)
monthly_coverage = sales_forecast_df.groupby(
    sales_forecast_df["InvoiceDate"].dt.to_period("M")
).agg(
    First_Date=("InvoiceDate", "min"),
    Last_Date=("InvoiceDate", "max"),
    Unique_Days=("InvoiceDate", "nunique")
)

# print(monthly_coverage)
monthly_coverage["Calender_Days"]=(sales_forecast_df.groupby(
    sales_forecast_df["InvoiceDate"].dt.to_period("M")
)["InvoiceDate"].apply(lambda x: x.dt.date.nunique()))
# print(monthly_coverage)

# - December 2009: transactions recorded through December 23.
# - December 2010: transactions recorded through December 23.
# - December 2011: transactions recorded only through December 9.
# We cannot assume December 2009 and 2010 are incomplete just because there are no transactions after December 23. The retailer may have stopped trading for the holidays.

# But December 2011 is clearly cut short by the dataset's end date.
# Step 61: Prepare our final monthly dataset
# Let's remove December 2011.
monthly_sales_clean=monthly_sales[
    monthly_sales["Month"] !=pd.Period("2011-12",freq="M")
].copy()
monthly_sales_clean["Month"]=(
    monthly_sales_clean["Month"].dt.to_timestamp()
)
monthly_sales_clean=monthly_sales_clean.sort_values("Month")
monthly_sales_clean=monthly_sales_clean.reset_index(drop=True)
# print(monthly_sales_clean)
# print("\n Final shape: ",monthly_sales_clean.shape)

# import matplotlib.pyplot as plt
# plt.figure(figsize=(14,6))
# plt.plot(monthly_sales_clean["Month"],monthly_sales_clean["Revenue"],marker="o")
# plt.title("Monthly Revenue Trend")
# plt.xlabel("Month")
# plt.ylabel("Revenue")
# plt.xticks(rotation=45)
# plt.grid(True)
# plt.tight_layout()
# plt.show()

nov_2010=monthly_sales_clean.loc[
    monthly_sales_clean["Month"] == "2010-11-01","Revenue"
].values[0]

nov_2011=monthly_sales_clean.loc[
    monthly_sales_clean["Month"] == "2011-11-01","Revenue"
].values[0]
growth=((nov_2011 - nov_2010) / nov_2010)*100
# print("November 2010: ",nov_2010)
# print("November 2011: ",nov_2011)
# print("Revenue Growth: ",round(growth,2),"%")

# Now we'll prepare data for machine learning.

# First, create a numerical time index.
monthly_sales_clean["Time_Index"]=range(len(monthly_sales_clean))
# print(monthly_sales_clean.head())
x=monthly_sales_clean[["Time_Index"]]
y=monthly_sales_clean["Revenue"]
# print("X shape:",x.shape)
# print("y shape: ",y.shape)
# print("\nx:")
# print(x.head())
# print("\ny:")
# print(y.head())

#first 18 months for trainning
x_train=x.iloc[:18]
y_train=y.iloc[:18]
#lost 6 months for testing
x_test=x.iloc[18:]
y_test=y.iloc[18:]
# print("x_train",x_train.shape)
# print("x_test",x_test.shape)
# print("y_train",y_train.shape)
# print("y_test",y_test.shape)

from sklearn.linear_model import LinearRegression
#create model
lr_model=LinearRegression()
#train model
lr_model.fit(x_train,y_train)
# print("Model training completed")
y_pred=lr_model.predict(x_test)
# print("Actual Revenue:")
# print(y_test.values)
# print("\n Predicted Revenue:")
# print(y_pred)

#Evaluate model performance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
import numpy as np
mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mse)
# print("MAE: ",round(mae,2))
# print("MSE:",round(mse,2))
# print("RMSE:",round(rmse,2))

# Visualize actual vs predicted revenue
# import matplotlib.pyplot as plt
# plt.figure(figsize=(12,6))
# plt.plot(x_test["Time_Index"],y_test,marker="o",label="Actual revenue")
# plt.plot(x_test["Time_Index"],y_pred,marker="o",label="Predicted Revenue")
# plt.title("Actual vs Predicted monthly revenue")
# plt.xlabel("Time Index")
# plt.ylabel("Revenue")
# plt.legend()
# plt.grid(True)
# plt.show()

# Extract the month number
monthly_sales_clean["Month_Number"]=(monthly_sales_clean["Month"].dt.month)
# print(monthly_sales_clean.head(15))
x=monthly_sales_clean[["Time_Index","Month_Number"]]
y=monthly_sales_clean["Revenue"]
x_train=x.iloc[:18]
y_train=y.iloc[:18]
x_test=x.iloc[18:]
y_test=y.iloc[18:]
# print(x_train.shape)
# print(x_test.shape)
lr_seasonal_model=LinearRegression()
lr_seasonal_model.fit(x_train,y_train)
y_pred_seasonal=lr_seasonal_model.predict(x_test)
# print("Predicted Revenue:")
# print(y_pred_seasonal)
#evaluate the model
mae_seasonal=mean_absolute_error(y_test,y_pred_seasonal)
mse_seasonal=mean_squared_error(y_test,y_pred_seasonal)
rmse_seasonal=np.sqrt(mse_seasonal)
# print("MAE:",round(mae_seasonal,2))
# print("MSE:",round(mse_seasonal,2))
# print("RMSE:",round(rmse_seasonal,2))

####Cyclical encoding
#create cyclic feature
import numpy as np
monthly_sales_clean["Month_Sin"]=np.sin(
    2*np.pi*monthly_sales_clean["Month_Number"] / 12
)
monthly_sales_clean["Month_Cos"]=np.cos(
    2*np.pi*monthly_sales_clean["Month_Number"] / 12
)
# print(
#     monthly_sales_clean[
#         ["Month_Number","Month_Sin","Month_Cos"]
#     ].head(15)
# )
#trai our third forecastig model
x=monthly_sales_clean[["Time_Index","Month_Sin","Month_Cos"]]
y=monthly_sales_clean["Revenue"]
x_train=x.iloc[:18]
y_train=y.iloc[:18]
x_test=x.iloc[18:]
y_test=y.iloc[18:]
# print("Training: ",x_train.shape)
# print("Testing: ",x_test.shape)
lr_cyclic_model=LinearRegression()
lr_cyclic_model.fit(x_train,y_train)
y_pred_cyclic=lr_cyclic_model.predict(x_test)
# print("Predicted Revenue: ")
# print(y_pred_cyclic)
mae_cyclic=mean_absolute_error(y_test,y_pred_cyclic)
mse_cyclic=mean_squared_error(y_test,y_pred_cyclic)
rmse_cyclic=np.sqrt(mse_cyclic)
# print("MAE:",round(mae_cyclic,2))
# print("MSE:",round(mse_cyclic,2))
# print("RMSE:",round(rmse_cyclic,2))

#lets visualizw all three models
# import matplotlib.pyplot as plt
# plt.figure(figsize=(14,7))
# plt.plot(x_test["Time_Index"],y_test,marker="o",linewidth=3,label="Acual Revenue")
# plt.plot(
#     x_test["Time_Index"],
#     y_pred,
#     marker="o",
#     label="Model 1"
# )

# plt.plot(
#     x_test["Time_Index"],
#     y_pred_seasonal,
#     marker="o",
#     label="Model 2"
# )

# plt.plot(
#     x_test["Time_Index"],
#     y_pred_cyclic,
#     marker="o",
#     label="Model 3"
# )

# plt.title("Sales Forecasting: Model Comparison")
# plt.xlabel("Time Index")
# plt.ylabel("Revenue (£)")
# plt.legend()
# plt.grid(True)
# plt.show()

#Before forecasting 2012 revenue, we need to address an important problem.

# We have only 24 months of data, and our test set contains just six months. A model might perform well on these six months but poorly on other periods.

# We'll learn Time Series Cross-Validation, where we train and test on multiple chronological windows.
from sklearn.model_selection import TimeSeriesSplit
tscv=TimeSeriesSplit(n_splits=3,test_size=3)
# for fold,(train_index,test_index) in enumerate(tscv.split(x),start=1):
    # print(f"\n Fold {fold}")
    # print("Training months: ",len(train_index))
    # print("Testing months: ",len(test_index))
    # print("Train indexes: ",train_index)
    # print("Test Index",test_index)
    # Notice that the first fold starts with 15 training months, not 12. This is because we have 24 total observations and reserve three months for each of three test folds.
#evaluate 3 model acros all fields
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error
import numpy as np
tscv=TimeSeriesSplit(n_splits=3,test_size=3)
fold_mae=[]
fold_rmse=[]
for fold,(train_index,test_index) in enumerate(tscv.split(x),start=1):
    x_train_fold=x.iloc[train_index]
    x_test_fold=x.iloc[test_index]
    y_train_fold=y.iloc[train_index]
    y_test_fold=y.iloc[test_index]
    model=LinearRegression()
    model.fit(x_train_fold,y_train_fold)
    predictions=model.predict(x_test_fold)
    mae=mean_absolute_error(y_test_fold,predictions)
    rmse=np.sqrt(mean_squared_error(y_test_fold,predictions))
    fold_mae.append(mae)
    fold_rmse.append(rmse)
#     print(f"\nFold {fold}")
#     print("MAE:",round(mae,2))
#     print("MSE:",round(rmse,2))
# print("\nAverage MAE:",round(np.mean(fold_mae),2))
# print("Average RMSE: ",round(np.mean(fold_rmse),2))

# Sales Forecasting – Lesson: Naive Forecasting
# A naive forecast predicts that the next month's sales will be equal to the previous month's sales
monthly_sales_clean["Naive_Prediction"]=(monthly_sales_clean["Revenue"].shift(1))
# print(monthly_sales_clean[["Month","Revenue","Naive_Prediction"]].tail(10))

#evaluate model
from sklearn.metrics import mean_absolute_error,mean_squared_error
import numpy as np
naive_actual=monthly_sales_clean["Revenue"].iloc[1:]
naive_pred=monthly_sales_clean["Naive_Prediction"].iloc[1:]
naive_mae=mean_absolute_error(naive_actual,naive_pred)
naive_rmse=np.sqrt(mean_squared_error(naive_actual,naive_pred))
# print("Naive MAE: ",round(naive_mae,2))
# print("Naive RMSE: ",round(naive_rmse,2))

#MOVING AVERAGE FORECASTING ==== Instead of using only the previous month's revenue, we calculate the average revenue of the previous three months.
monthly_sales_clean["Moving_Average_Prediction"]=(
    monthly_sales_clean["Revenue"]
    .rolling(window=3)
    .mean()
    .shift(1)
    )
# print(monthly_sales_clean[["Month","Revenue","Moving_Average_Prediction"]].tail(10))
#evaluate model
actual=monthly_sales_clean["Revenue"].iloc[3:]
predicted=monthly_sales_clean["Moving_Average_Prediction"].iloc[3:]
mae=mean_absolute_error(actual,predicted)
rmse=np.sqrt(mean_squared_error(actual,predicted))
# print("Moving Average MAE: ",round(mae,2))
# print("Moving Average RMSE: ",round(rmse,2))

# : Random Forest Regression
# Now we'll try a machine learning algorithm to predict monthly revenue
x=monthly_sales_clean[["Time_Index","Month_Sin","Month_Cos"]]
y=monthly_sales_clean["Revenue"]
# print("X shape",x.shape)
# print("y shape",y.shape)
x_train=x.iloc[:18]
x_test=x.iloc[18:]
y_train=y.iloc[:18]
y_test=y.iloc[18:]
# print("x_train:",x_train.shape)
# print("x_test:",x_test.shape)
# print("y_train:",y_train.shape)
# print("y_test:",y_test.shape)

from sklearn.ensemble import RandomForestRegressor
rf_forecast_model=RandomForestRegressor(n_estimators=200,max_depth=5,random_state=42)
rf_forecast_model.fit(x_train,y_train)
rf_predictions=rf_forecast_model.predict(x_test)
# print("Random Forest Predictions: ")
# print(rf_predictions)
# print("\n Actual REvenue:")
# print(y_test.values)
#evaluate
from sklearn.metrics import mean_absolute_error,mean_squared_error
import numpy as np
rf_mae=mean_absolute_error(y_test,rf_predictions)
rf_rmse=np.sqrt(mean_squared_error(y_test,rf_predictions))
# print("Random Forest MAE:",round(rf_mae,2))
# print("Random Forest RMSE:",round(rf_rmse,2))

# Feature Importance
# Let's discover which features Random Forest considers important.
feature_importance=pd.DataFrame({
    "Feature":x.columns,
    "Importance":rf_forecast_model.feature_importances_
})
feature_importance=feature_importance.sort_values(by="Importance",ascending=False)
# print(feature_importance)

# Compare all forecasting models visually
# import matplotlib.pyplot as plt
# plt.figure(figsize=(14,7))
# plt.plot(x_test["Time_Index"],y_test,marker="o",linewidth=3,label="Actual Revenue")
# plt.plot(x_test["Time_Index"],y_pred_cyclic,marker="o",label="Random Forest")
# plt.title("Sales Forecasting: Actual vs Predicted")
# plt.xlabel("Time Index")
# plt.ylabel("Revenue")
# plt.legend()
# plt.grid(True)
# plt.show()

##Forecast future sales
# Now we'll prepare the model to predict December 2011 and future months.
# First, let's understand the limitation: our dataset ends on December 9, 2011, and we removed December because it was incomplete. So our first forecast will be December 2011, but it is a historical-data exercise, not a reliable production forecast.

#createfuture data
future_months = pd.date_range(
    start="2011-12-01",
    periods=6,
    freq="MS"
)

future_df = pd.DataFrame({
    "Month": future_months
})

future_df["Time_Index"] = range(
    len(monthly_sales_clean),
    len(monthly_sales_clean) + len(future_df)
)

future_df["Month_Number"] = future_df["Month"].dt.month

future_df["Month_Sin"] = np.sin(
    2 * np.pi * future_df["Month_Number"] / 12
)

future_df["Month_Cos"] = np.cos(
    2 * np.pi * future_df["Month_Number"] / 12
)

# print(future_df)
# Predict future revenue using Random Forest
future_x=future_df[["Time_Index","Month_Sin","Month_Cos"]]
future_predictions=rf_forecast_model.predict(future_x)
future_df["Predicted_Revenue"]=future_predictions
# print(future_df[["Month","Predicted_Revenue"]])

# Sales Forecasting – Saving ML Model

import joblib
joblib.dump(rf_forecast_model,"random_forest_forecasting.pk1")
# print("Model saved successfully")
loaded_model=joblib.load("random_forest_forecasting.pk1")
# print("Model loaded successfully")
loaded_predictions=loaded_model.predict(future_x)
# print(loaded_predictions)


# ============================================================
# SMART CUSTOMER INTELLIGENCE SYSTEM
# PRODUCT RECOMMENDATION SYSTEM
# ============================================================


# ============================================================
# PART 0: PREPARE TRAINING AND TESTING DATA
# ============================================================

# Split data chronologically
cutoff_date = "2011-09-01"

train_recommendation = recommendation_df[
    recommendation_df["InvoiceDate"] < cutoff_date
].copy()

test_recommendation = recommendation_df[
    recommendation_df["InvoiceDate"] >= cutoff_date
].copy()

# Create customer-product interaction data
train_user_item = (
    train_recommendation
    .groupby(["Customer ID", "StockCode"])["Quantity"]
    .sum()
    .reset_index()
)

# Create customer-product matrix
train_user_item_matrix = train_user_item.pivot(
    index="Customer ID",
    columns="StockCode",
    values="Quantity"
).fillna(0)

# Create product information
product_info = (
    recommendation_df
    .drop_duplicates("StockCode")
    .set_index("StockCode")["Description"]
)

# Display dataset information
# print("Training data:", train_recommendation.shape)
# print("Testing data:", test_recommendation.shape)
# print("Training matrix:", train_user_item_matrix.shape)


# ============================================================
# PART 1: USER-BASED COLLABORATIVE FILTERING
# ============================================================

from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import numpy as np
import pandas as pd


# convert customer-product matrix into binary interactions
train_binary = (train_user_item_matrix > 0).astype(int)

# convert into sparse matrix
train_sparse = csr_matrix(train_binary.values)

# create user-based KNN model
knn_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=6,
    n_jobs=1
)

# train user-based model
knn_model.fit(train_sparse)

# print("User-Based KNN Model Trained Successfully")


# ============================================================
# PART 2: PREPARE EVALUATION CUSTOMERS
# ============================================================

# select customers present in both datasets
test_customers = train_user_item_matrix.index.intersection(
    test_recommendation["Customer ID"].unique()
)

# Evaluate first 500 customers
evaluation_customers = test_customers[:500]

# print("Evaluation Customers:", len(evaluation_customers))


# ============================================================
# PART 3: PRECOMPUTE ACTUAL FUTURE PURCHASES
# ============================================================

# Precompute actual purchased products for each customer
# This avoids repeatedly filtering the entire test DataFrame.

test_actual_items = (
    test_recommendation
    .groupby("Customer ID")["StockCode"]
    .apply(set)
    .to_dict()
)

# print("Test customer groups prepared:", len(test_actual_items))


# ============================================================
# PART 4: USER-BASED RECOMMENDATION FUNCTION
# ============================================================

def recommend_user_based(customer_id, top_n=10):

    # Check whether customer exists
    if customer_id not in train_user_item_matrix.index:
        print("Customer not found in training data.")
        return pd.DataFrame()

    # find customer index
    customer_index = train_user_item_matrix.index.get_loc(customer_id)

    # find nearest customers
    distances, indices = knn_model.kneighbors(
        train_sparse[customer_index],
        n_neighbors=6
    )

    # similarity scores
    similarities = 1 - distances.flatten()

    # Remove target customer
    neighbor_ids = train_user_item_matrix.index[indices.flatten()]

    mask = neighbor_ids != customer_id

    neighbor_ids = neighbor_ids[mask]
    similarities = similarities[mask]

    # get neighbor purchases
    neighbor_purchases = train_binary.loc[neighbor_ids]

    # calculate recommendation scores
    scores = neighbor_purchases.T @ similarities

    # remove already purchased product
    scores = scores[train_binary.loc[customer_id] == 0]

    # top recommendations
    recommendations = scores.sort_values(
        ascending=False
    ).head(top_n)

    # convert to DataFrame
    result = recommendations.to_frame(
        name="Recommendation_Score"
    ).join(product_info)

    return result


# Test your user-based recommendation function
user_recommendations = recommend_user_based(
    customer_id=12347.0,
    top_n=10
)

# print("\nUser-Based Recommendations")
# print(user_recommendations)


# ============================================================
# PART 5: POPULARITY-BASED RECOMMENDATION
# ============================================================

# count unique customers purchasing each product
product_popularity = train_user_item_matrix.gt(0).sum(axis=0)

# get top 10 most popular products
popular_products = product_popularity.sort_values(
    ascending=False
).head(10)

# print("\nTop 10 Popular Products:")
# print(popular_products)


# ============================================================
# PART 6: ITEM-BASED COLLABORATIVE FILTERING
# ============================================================

# transpose customer-product matrix
item_user_matrix = train_user_item_matrix.T

# convert product-customer matrix into binary interactions
item_binary = (item_user_matrix > 0).astype(int)

# convert into sparse matrix
item_sparse = csr_matrix(item_binary.values)

# create item-based KNN model
# n_neighbors=21 means 20 similar products because
# the original product is included.
# We are experimenting with 20 similar products.

item_knn_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=21,
    n_jobs=1
)

# train model
item_knn_model.fit(item_sparse)

# print("\nItem-Based KNN Model Trained Successfully")
# print("Products:", item_sparse.shape[0])
# print("Customers:", item_sparse.shape[1])
# print("Best Item KNN model = 20 neighbors")


# ============================================================
# PART 7: ITEM-BASED RECOMMENDATION FUNCTION
# ============================================================

def recommend_items(customer_id, top_n=10):

    # Check whether customer exists
    if customer_id not in train_user_item_matrix.index:
        return pd.DataFrame()

    # Get products purchased by customer
    purchased_products = train_user_item_matrix.loc[customer_id]

    purchased_products = purchased_products[
        purchased_products > 0
    ].index.tolist()

    if len(purchased_products) == 0:
        return pd.DataFrame()

    # Get product indexes
    product_indices = [
        item_user_matrix.index.get_loc(product)
        for product in purchased_products
        if product in item_user_matrix.index
    ]

    # Find similar products for all purchased products together
    distances, indices = item_knn_model.kneighbors(
        item_sparse[product_indices],
        n_neighbors=21
    )

    recommendation_scores = {}

    # Calculate recommendation scores
    for row in range(len(product_indices)):

        similarities = 1 - distances[row]

        for similarity, neighbor_index in zip(
            similarities, indices[row]
        ):

            recommended_product = item_user_matrix.index[
                neighbor_index
            ]

            if recommended_product not in purchased_products:

                recommendation_scores[recommended_product] = (
                    recommendation_scores.get(recommended_product, 0)
                    + similarity
                )

    # Sort recommendations
    recommendations = sorted(
        recommendation_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    # Create DataFrame
    result = pd.DataFrame(
        recommendations,
        columns=["StockCode", "Recommendation_Score"]
    )

    # Add product descriptions
    result = result.merge(
        product_info.reset_index(),
        on="StockCode",
        how="left"
    )

    return result.set_index("StockCode")


# Test your item-based recommendation function
item_recommendations = recommend_items(
    customer_id=12347.0,
    top_n=10
)

# print("\nItem-Based Recommendations")
# print(item_recommendations)


# ============================================================
# PART 8: EVALUATE USER-BASED MODEL
# ============================================================

def evaluate_user_recommendations(customer_ids, top_n=10):

    precision_scores = []
    recall_scores = []

    for customer_id in customer_ids:

        # Generate recommendations
        recommended = recommend_user_based(
            customer_id=customer_id,
            top_n=top_n
        )

        recommended_items = set(recommended.index)

        # Actual products purchased in test data
        actual_items = test_actual_items.get(customer_id, set())

        if len(actual_items) == 0:
            continue

        # Find matching products
        hits = actual_items.intersection(recommended_items)

        # Calculate metrics
        precision = len(hits) / top_n
        recall = len(hits) / len(actual_items)

        precision_scores.append(precision)
        recall_scores.append(recall)

    return {
        "Precision@10": np.mean(precision_scores),
        "Recall@10": np.mean(recall_scores)
    }


# Evaluate user-based model on 500 customers
user_results_500 = evaluate_user_recommendations(
    evaluation_customers,
    top_n=10
)

# print("\nUser-Based CF - 500 Customers")
# print("--------------------------------")
# print(user_results_500)


# ============================================================
# PART 9: EVALUATE ITEM-BASED MODEL
# ============================================================

def evaluate_item_recommendations(customer_ids, top_n=10):

    precision_scores = []
    recall_scores = []

    for customer_id in customer_ids:

        # Actual products purchased in test data
        actual_items = test_actual_items.get(customer_id, set())

        if len(actual_items) == 0:
            continue

        # Generate recommendation
        recommended = recommend_items(
            customer_id=customer_id,
            top_n=top_n
        )

        recommended_items = set(recommended.index)

        # Find matching products
        hits = actual_items.intersection(recommended_items)

        precision = len(hits) / top_n
        recall = len(hits) / len(actual_items)

        precision_scores.append(precision)
        recall_scores.append(recall)

    return {
        "Precision@10": np.mean(precision_scores),
        "Recall@10": np.mean(recall_scores)
    }


# Evaluate item-based model on 500 customers
item_results_500 = evaluate_item_recommendations(
    evaluation_customers,
    top_n=10
)

# print("\nItem-Based CF - 500 Customers")
# print("--------------------------------")
# print(item_results_500)


# ============================================================
# PART 10: POPULARITY-BASED EVALUATION
# ============================================================

# We'll recommend the same 10 popular products to each customer,
# excluding products they already purchased.

popularity_precision = []
popularity_recall = []

for customer_id in evaluation_customers:

    # products already purchased by customer
    already_purchased = set(
        train_user_item_matrix.columns[
            train_user_item_matrix.loc[customer_id] > 0
        ]
    )

    # recommend popular products not already purchased
    recommendations = [
        product
        for product in popular_products.index
        if product not in already_purchased
    ][:10]

    recommendations = set(recommendations)

    # actual purchases in testing period
    actual = test_actual_items.get(customer_id, set())

    # find correct recommendations
    relevant = recommendations.intersection(actual)

    # calculate metrics
    precision = len(relevant) / 10
    recall = len(relevant) / len(actual) if actual else 0

    popularity_precision.append(precision)
    popularity_recall.append(recall)


# Calculate average results
popularity_results_500 = {
    "Precision@10": np.mean(popularity_precision),
    "Recall@10": np.mean(popularity_recall)
}

# print("\nPopularity-Based Results - 500 Customers")
# print("------------------------------------------")
# print(popularity_results_500)


# ============================================================
# PART 11: FINAL MODEL COMPARISON
# ============================================================

comparison_df = pd.DataFrame(
    {
        "User-Based CF": user_results_500,
        "Item-Based CF": item_results_500,
        "Popularity-Based": popularity_results_500
    }
)

# print("\nFINAL RECOMMENDATION MODEL COMPARISON")
# print("--------------------------------------")
# print(comparison_df)


# ============================================================
# step 12: SAVE ITEM-BASED RECOMMENDATION MODEL
# ============================================================

import os
import joblib
# create models directory
os.makedirs("models",exist_ok=True)

# save recommendation model and required data
recommendation_artifacts={
    "item_knn_model": item_knn_model,
    "item_sparse": item_sparse,
    "item_user_matrix": item_user_matrix,
    "train_user_item_matrix": train_user_item_matrix,
    "product_info": product_info
}

joblib.dump(
    recommendation_artifacts,
    "models/item_recommendation_model.pk1"
)
# print("Item-based recommendation model saved successfully")