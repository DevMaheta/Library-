import pandas as pd
file_path=file_path=r"C:/aiml/smartcustomerintelligence/data/raw/online_retail.xlsx"
#read both sheets
df1=pd.read_excel(file_path, engine="calamine", sheet_name="Year 2009-2010")
df2=pd.read_excel(file_path, engine="calamine", sheet_name="Year 2010-2011")
#combine both datasets 
df=pd.concat([df1,df2],ignore_index=True)
# print("\n first five rows: ")
# print(df.head(10))
# print("\n Missing values: ")
# print(df.isnull().sum())
# print("\n Duplicate rows: ")
# print(df.duplicated().sum())

#lets clean duplicate values
duplicates=df[df.duplicated(keep=False)]
# print("Total duplicate records: ",len(duplicates))
# print("\n First 10 duplicate records: ")
# print(duplicates.head(10))
# #check duplicate invoice and product combination 
# print("\n Duplicate invoice and stockcode combinations: ")
# print(df.duplicated(
#         subset=["Invoice","StockCode"]
#         ).sum()
#     )
df_clean=df.drop_duplicates()
# print("Original rows",len(df))
# print("Cleaned rows:",len(df_clean))
# print("Remaining duplicates:",df_clean.duplicated().sum())
# print("Removal rows: ",len(df) - len(df_clean))
# #show repeated invoice product info.
# repeated=df[df.duplicated(subset=["Invoice","StockCode"],keep=False)]
# print(repeated[["Invoice","StockCode","Description","Quantity","Price","Customer ID"]].head(20))

#count missing customer id
missing_customer=df_clean[df_clean["Customer ID"].isnull()]
# print("Missing Customer ID rows:",len(missing_customer))
# #check their transaction quantities
# print("\nQuantity statasticks: ")
# print(missing_customer["Quantity"].describe())
# #check there countries 
# print("\n Top 10 countries ")
# print(missing_customer["Country"].value_counts().head(10))
# #check their invoice numbers 
# print("\n Invoice examples ")
# print(missing_customer["Invoice"].head(10))

#Dataset A keep all records for sales analysis
sales_df=df_clean.copy()
#DAtaset B only record with customer ids
customer_df=df_clean.dropna(subset=["Customer ID"]).copy()
# print("Sales Datasets:",sales_df.shape)
# print("Customer Dataset: ",customer_df.shape)
# print("\n Missing Customer IDs in sales dataset:")
# print(sales_df["Customer ID"].isnull().sum())
# print("\n Missing Customer IDs in Customer Dataset")
# print(customer_df["Customer ID"].isnull().sum())


# 1. Negative quantities
negative_qty = sales_df[sales_df["Quantity"] < 0]

# 2. Negative prices
negative_prices = sales_df[sales_df["Price"] < 0]

# 3. Cancelled invoices
cancelled = sales_df[
    sales_df["Invoice"].astype(str).str.startswith("C")
]

# 4. Normal positive-quantity transactions
positive_qty = sales_df[
    sales_df["Quantity"] > 0
]

# print("Negative Quantity Rows:", len(negative_qty))

# print("Negative Price Rows:", len(negative_prices))

# print("Cancelled Invoice Rows:", len(cancelled))

# print("Positive Quantity Rows:", len(positive_qty))

# Inspect negative transactions
# print("\nNegative Quantity Examples:")
# print(
#     negative_qty[
#         ["Invoice", "StockCode", "Quantity", "Price"]
#     ].head(10)
# )

#create a separate copy for revenue analysis
revenue_df=sales_df.copy()
#calculate revanue
revenue_df["Revenue"]=(revenue_df["Quantity"] * revenue_df["Price"])
# print("First 10 transactions")
# print(
#     revenue_df[["Invoice","StockCode","Price","Revenue"]
#     ].head(10)
# )
# print("\n Total Revenue:")
# print(revenue_df["Revenue"].sum())
# print("\n Average revenue per transaction line")
# print(revenue_df["Revenue"].mean())

#revenuee including all records
total_revenue=revenue_df["Revenue"].sum()
#revenue from positive quantity records only
sales_only=revenue_df[revenue_df["Quantity"] > 0]
sales_revenue=sales_only["Revenue"].sum()
#revenue from negative quantity records
return_revenue=revenue_df[revenue_df["Quantity"] < 0]["Revenue"].sum()

# print("Total Revenue: ",total_revenue)
# print("Sales Revenue: ",sales_revenue)
# print("Return Revenue: ",return_revenue)
# print("Difference: ",sales_revenue - total_revenue)

##Monthly sales analysis
#work with positive sales transaction 
monthly_df=revenue_df[revenue_df["Quantity"] > 0].copy()
#extract month and year 
monthly_df["YearMonth"]=(monthly_df["InvoiceDate"].dt.to_period("M"))
#group by month and calculate revenue 
monthly_sales=(monthly_df.groupby("YearMonth")["Revenue"].sum())
# print("Monthly Revenue: ")
# print(monthly_sales)
# #Visualize monthly revenue
# import matplotlib.pyplot as plt
# monthly_sales.plot(kind="line",figsize=(12,5),marker="o")
# plt.title("Monthly Sales Revenue")
# plt.xlabel("Month")
# plt.ylabel("Revenue")
# plt.xticks(rotation=45)
# plt.grid(True)
# plt.tight_layout()
# plt.show()
# print(monthly_sales.sort_values(ascending=False).head(5))
# print("\n Lowest 5 months ")
# print(monthly_sales.sort_values().head(5))

#RFM Recency Frequency Monetary analysis
#create customer analysis data
rfm_df=customer_df.copy()
#calculate transaction revenue 
rfm_df["Revenue"]=(rfm_df["Quantity"]*rfm_df["Price"])
#keep positive sales transaction for initial rfm analysis
rfm_df=rfm_df[(rfm_df["Quantity"] > 0) & (rfm_df["Price"] > 0)].copy()
# print("RFM Dataset Shape: ",rfm_df.shape)
# print(rfm_df.head())

#set analysis date one day after the transaction 
snapshot_date=rfm_df["InvoiceDate"].max()+pd.Timedelta(days=1)
#calculate RFM
rfm=rfm_df.groupby("Customer ID").agg({
    "InvoiceDate":lambda x:(
        snapshot_date - x.max()
    ).days,
    "Invoice":"nunique",
    "Revenue":"sum"
})
#rename columns
#Recency	Days since last purchase	Lower is better
# Frequency	Number of unique invoices	Higher is better
# Monetary	Total purchase revenue	Higher is better
rfm.rename(columns={
    "InvoiceDate":"Recency",
    "Invoice":"Frequency",
    "Revenue":"Monetary"
},inplace=True)
# print("RFM Dataset: ")
# print(rfm.head(10))
# print("\n RFM Shape: ",rfm.shape)
# print("\n RFM Summary: ")
# print(rfm.describe())
#give poits to this customer behavior
#Recency= lower number of days get higheer score
rfm["R_SCORE"]=pd.qcut(
    rfm["Recency"].rank(method="first"),q=5,labels=[5,4,3,2,1]
)
#Frequency higher invoice counts gets higher score
rfm["F_SCORE"]=pd.qcut(
    rfm["Frequency"].rank(method="first"),q=5,labels=[1,2,3,4,5]   
)
#Monetary higher invoice counts gets higher score
rfm["M_SCORE"]=pd.qcut(
    rfm["Monetary"].rank(method="first"),q=5,labels=[1,2,3,4,5]   
)
# print(rfm.head(10))
# combined rfm score
rfm["RFM_SCORE"]=(
    rfm["R_SCORE"].astype(int)+
    rfm["F_SCORE"].astype(int)+
    rfm["M_SCORE"].astype(int)
) 
# print(rfm[["Recency","Frequency","Monetary","R_SCORE","F_SCORE","M_SCORE"]].head(10))

#Customer segmentation model
def segment_customer(row):
    if row["RFM_SCORE"] >= 13 :
        return "Champion Customer"
    elif row["RFM_SCORE"] >= 10 :
        return "Loyal Customer"
    elif row["RFM_SCORE"] >= 7 :
        return "Potenial Customer"
    elif row["RFM_SCORE"] >= 5 :
        return "At risk"
    else:
        return "customer Lost"

rfm["Segment"]=rfm.apply(segment_customer,axis=1)

# print(rfm["Segment"].value_counts())
#visualize
# import matplotlib.pyplot as plt
# import seaborn as sns 
# segment_counts=rfm["Segment"].value_counts()
# plt.figure(figsize=(10,6))
# sns.barplot(x=segment_counts.index,y=segment_counts.values)
# plt.title("Customer segmentation analysis")
# plt.xlabel("Customer segment ")
# plt.ylabel("number of customers ")
# plt.xticks(rotation=30)
# plt.tight_layout()
# plt.show()

#calculate the percentage of each customer segment
segment_counts=rfm["Segment"].value_counts()
segment_percentage=(rfm["Segment"].value_counts(normalize=True)*100)
segment_summary=pd.DataFrame({"Customers": segment_counts,"Percentage": segment_percentage.round(2)})
# print(segment_summary)
# #piechart
# plt.figure(figsize=(9,7))
# plt.pie(segment_summary["Customers"],labels=segment_summary.index,autopct="%1.1f%%",startangle=90)
# plt.title("Customer segment distribution")
# plt.show()

import matplotlib.pyplot as plt
import seaborn as sns
#A segment with the most customers doesn't necessarily generate the most revenue.
segment_revenue=rfm.groupby("Segment")["Monetary"].sum()
# print("Revenue by customer segment: ")
# print(segment_revenue.sort_values(ascending=False))
# #visualize
# plt.figure(figsize=(10,6))
# sns.barplot(x=segment_revenue.sort_values(ascending=False).index,
#             y=segment_revenue.sort_values(ascending=False).values)
# plt.title("Revenue generayted by customer segment")
# plt.xlabel("Customer segment ")
# plt.ylabel("total revenue ")
# plt.xticks(rotation=30)
# plt.tight_layout()
# plt.show()

#Calculate average spending per customer 
segment_analysis=rfm.groupby("Segment").agg({
    "Monetary":["sum","mean"],
    "Frequency":"mean",
    "Recency":"mean"
})
segment_analysis.columns=[
    "Total_Revenue",
    "Average_Spending",
    "Average_Frequency",
    "Average_Recency"
]
# print(segment_analysis.sort_values("Average_Spending",ascending=False).round(2))

# print("===============Customer Inteligence Report==============")
# print("\n 1.Total Customers ",len(rfm))
# print("\n 2.Customer Segments:")
# print(rfm["Segment"].value_counts())
# print("\n 3.Revenue by segment: ")
# print(rfm.groupby("Segment")["Monetary"]
#     .sum()
#     .sort_values(ascending=False)
#     .round(2))
# print("\n 4.Average Customer Spending: ")
# print(
#     rfm.groupby("Segment")["Monetary"]
#     .mean()
#     .sort_values(ascending=False)
#     .round(2)
# )
# print("\n 5.Average purchase frequency: ")
# print(
#     rfm.groupby("Segment")["Frequency"]
#     .mean()
#     .sort_values(ascending=False)
#     .round(2)
# )
# print("=========Report Completed============")


