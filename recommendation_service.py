import joblib
import pandas as pd
from pathlib import Path

# ============================================================
# LOAD SAVED RECOMMENDATION MODEL
# ============================================================

# Get project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Model path
MODEL_PATH = (
    PROJECT_DIR /
    "models" /
    "item_recommendation_model.pk1"
)

# Load model
recommendation_artifacts = joblib.load(MODEL_PATH)

print("Recommendation model loaded successfully!")

# Extract saved components
item_knn_model=recommendation_artifacts["item_knn_model"]
item_sparse = recommendation_artifacts["item_sparse"]
item_user_matrix = recommendation_artifacts["item_user_matrix"]
train_user_item_matrix = recommendation_artifacts["train_user_item_matrix"]
product_info = recommendation_artifacts["product_info"]

# print("Recommendation model loaded successfully!")

def recommend_products(customer_id,top_n=10):
    # check whether customer exists
    if customer_id not in train_user_item_matrix.index:
        print("Customer ID not found")
        return None

    #get products purchased by customer 
    purchased_products=train_user_item_matrix.loc[customer_id]
    purchased_products=purchased_products[
        purchased_products > 0
    ].index.tolist()

    if len(purchased_products) == 0:
        print("No purchase history found")
        return None

    # Get product indexes
    product_indices=[
        item_user_matrix.index.get_loc(product)
        for product in purchased_products
        if product in item_user_matrix.index
    ]
    # Find similar products
    distances,indices=item_knn_model.kneighbors(
        item_sparse[product_indices],
        n_neighbors=21
    )
    recommendation_scores={}

    # calculate recommendaion scores
    for row in range(len(product_indices)):
        similarities=1-distances[row]
        for similarity,neighbor_index in zip(
            similarities,indices[row]
        ):
            recommendation_product=item_user_matrix.index[neighbor_index]
            # exclude already purchased products
            if recommendation_product not in purchased_products:
                recommendation_scores[recommendation_product]=(
                    recommendation_scores.get(recommendation_product,0)+similarity
                )
    # sort recommendations
    recommendations=sorted(
        recommendation_scores.items(),
        key=lambda x:x[1],
        reverse=True
    )[:top_n]

    # create data frame
    result=pd.DataFrame(
        recommendations,
        columns=["StockCode","Recommendation_Score"]
    )

    # Add product descriptions
    result=result.merge(
        product_info.reset_index(),
        on="StockCode",
        how="left"
    )
    return result.set_index("StockCode")

# # Test recommendation system 
# customer_id=12347
# recommendations=recommend_products(
#     customer_id,
#     top_n=10
# )
# print("\n Recommended products:")
# print(recommendations)

# # test different customers
# test_customers=[12347,12348,12349,12350]
# for customer_id in test_customers:
#     print("\n Customer ID: ",customer_id)
#     recommendations=recommend_products(customer_id,top_n=5)
#     print(recommendations)

