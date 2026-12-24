#Exploratory data analysis
import pandas as pd

file_path = r"C:/aiml/smartcustomerintelligence/data/raw/online_retail.xlsx"
#load both sheets
sheets = pd.read_excel(file_path, engine="calamine", sheet_name=None)
for sheet_name, df in sheets.items():
    print("\n==============")
    print("SHEET: ",sheet_name)
    print("\n==============")
    #no. of rows and columns 
    print("\nDataset Shape: ")
    print(df.shape)
    print("\nDataste Information:")
    df.info()
    print("\n Misiing values")
    print(df.isnull().sum())
    print("\nDuplicate rows")
    print(df.duplicated().sum())
    print("\nStatastical summary:")
    print(df.describe())    


    ######
#     3. Customer churn prediction
# Not started
# - Define an inactivity-based churn label
# - Feature engineering
# - Logistic Regression
# - Random Forest
# - XGBoost
# - Model evaluation
# 4. Sales forecasting
# Not started
# - Daily/monthly sales time series
# - Trend and seasonality
# - Forecasting model
# - Forecast evaluation
# 5. Product recommendation system
# Not started
# - Customer-product interaction matrix
# - Collaborative filtering
# - Recommend products
# - Evaluate recommendations
# 6. Interactive dashboard
# Not started
# - Learn Streamlit
# - Customer segmentation dashboard
# - Churn prediction interface
# - Sales forecasting charts
# - Product recommendations
# 7. Professional project completion
# Not started
# - Organize Python files
# - Git and GitHub
# - README documentation
# - Testing and debugging
# - Deployment
