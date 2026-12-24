import joblib 
from pathlib import Path
import streamlit as st
import plotly.express as px
import pandas as pd
import io
import numpy as np
import sys
# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

###OPTIONAL PROJECT RECOMMENDATION MODEL

try:
    from recommendation_service import recommend_products
    RECOMMENDATION_AVAILABLE=True
except (ImportError,FileNotFoundError,OSError):
    recommend_products=None
    RECOMMENDATION_AVAILABLE=False



# from recommendation_service import recommend_products
# ============================================================
# SMART CUSTOMER INTELLIGENCE SYSTEM
# Main Dashboard
# ============================================================

st.set_page_config(
    page_title="Smart Customer Intelligence",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #F3F6FA;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #172554;
}

/* Sidebar headings and labels */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #FFFFFF !important;
}

/* Sidebar dropdown box */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

/* Dropdown selected value */
[data-testid="stSidebar"] [data-baseweb="select"] span {
    color: #172554 !important;
}

/* Dropdown arrow */
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #172554 !important;
}

/* Dropdown options */
div[data-baseweb="popover"] [role="option"] {
    color: #172554 !important;
    background-color: #FFFFFF !important;
}

/* Main title */
.main-title {
    color: #172554;
    font-size: 34px;
    font-weight: 700;
}

/* Subtitle */
.subtitle {
    color: #64748B;
    font-size: 16px;
}

/* Metric cards */
.metric-card {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #0D9488;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
}

.metric-label {
    color: #64748B;
    font-size: 14px;
}

.metric-value {
    color: #172554;
    font-size: 28px;
    font-weight: bold;
}

/* Buttons */
.stButton > button {
    background-color: #0D9488;
    color: #FFFFFF;
    border-radius: 8px;
    border: none;
}

.stButton > button:hover {
    background-color: #0F766E;
    color: #FFFFFF;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* Section headings */
h1, h2, h3 {
    color: #172554;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📊 Smart Intelligence")

st.sidebar.markdown("---")

st.sidebar.subheader("Upload Business Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Choose CSV or Excel file",
    type=["csv", "xlsx", "xls"],
    key="business_dataset_uploader"
)

st.sidebar.markdown("---")

page = st.sidebar.selectbox(
    "Navigation",
    [
        "Dashboard Overview",
        "Data Upload",
        "Customer Segmentation",
        "Churn Prediction",
        "Sales Forecasting",
        "Product Recommendation"
    ],
    key="main_navigation"
)


#

# ============================================================
# DATA LOADER
# ============================================================

@st.cache_data
def preview_uploaded_file(file_bytes, file_name):

    file = io.BytesIO(file_bytes)

    if file_name.lower().endswith(".csv"):

        return pd.read_csv(file, nrows=10)

    excel = pd.ExcelFile(file, engine="calamine")

    retail_sheets = [
        "Year 2009-2010",
        "Year 2010-2011"
    ]

    sheets = (
        retail_sheets
        if all(s in excel.sheet_names for s in retail_sheets)
        else [excel.sheet_names[0]]
    )

    previews = []

    for sheet in sheets:

        preview = pd.read_excel(
            excel,
            sheet_name=sheet,
            nrows=10
        )

        previews.append(preview)

    return pd.concat(previews, ignore_index=True)


@st.cache_data
def process_uploaded_file(file_bytes, file_name):

    file = io.BytesIO(file_bytes)

    if file_name.lower().endswith(".csv"):

        df = pd.read_csv(file)

    else:

        excel = pd.ExcelFile(file, engine="calamine")

        retail_sheets = [
            "Year 2009-2010",
            "Year 2010-2011"
        ]

        sheets = (
            retail_sheets
            if all(s in excel.sheet_names for s in retail_sheets)
            else [excel.sheet_names[0]]
        )

        dataframes = []

        for sheet in sheets:

            sheet_df = pd.read_excel(
                excel,
                sheet_name=sheet
            )

            dataframes.append(sheet_df)

        df = pd.concat(dataframes, ignore_index=True)

    return df

# ============================================================
# CHURN MODEL LOADER
# ============================================================

@st.cache_resource
def load_churn_models():

    project_dir = Path(__file__).resolve().parent.parent
    models_dir = project_dir / "models"

    churn_model = joblib.load(
        models_dir / "churn_prediction_model.pkl"
    )

    churn_scaler = joblib.load(
        models_dir / "churn_scaler.pkl"
    )

    churn_features = joblib.load(
        models_dir / "churn_features.pkl"
    )

    return churn_model, churn_scaler, churn_features

# ============================================================
# SALES FORECAST MODEL LOADER
# ============================================================

@st.cache_resource
def load_forecast_model():

    project_dir = Path(__file__).resolve().parent.parent

    # Check possible model locations and extensions
    possible_paths = [
        project_dir / "models" / "random_forest_forecasting.pkl",
        project_dir / "random_forest_forecasting.pkl",
        project_dir / "data" / "models" / "random_forest_forecasting.pkl",
        project_dir / "models" / "random_forest_forecasting.pk1",
        project_dir / "random_forest_forecasting.pk1",
        project_dir / "data" / "models" / "random_forest_forecasting.pk1"
    ]

    model_path = next(
        (path for path in possible_paths if path.exists()),
        None
    )

    if model_path is None:

        raise FileNotFoundError(
            "Forecasting model not found. Checked locations:\n" +
            "\n".join(str(path) for path in possible_paths)
        )

    forecast_model = joblib.load(model_path)

    print("Forecasting model loaded from:", model_path)

    return forecast_model
# ============================================================
# CHURN FEATURE ENGINEERING
# ============================================================

def prepare_churn_features(df):

    required_columns = [
        "Invoice",
        "InvoiceDate",
        "Customer ID",
        "Quantity",
        "Price"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.copy()

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce"
    )

    df["Quantity"] = pd.to_numeric(
        df["Quantity"],
        errors="coerce"
    )

    df["Price"] = pd.to_numeric(
        df["Price"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "InvoiceDate",
            "Customer ID",
            "Invoice",
            "Quantity",
            "Price"
        ]
    )

    # Use genuine purchases only
    df = df[
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    if df.empty:
        raise ValueError("No valid purchase transactions found.")

    # Define observation period
    latest_date = df["InvoiceDate"].max()

    cutoff_date = (
        latest_date - pd.Timedelta(days=90)
    )

    observation_start = (
        cutoff_date - pd.Timedelta(days=180)
    )

    observation_df = df[
        (df["InvoiceDate"] >= observation_start) &
        (df["InvoiceDate"] < cutoff_date)
    ].copy()

    if observation_df.empty:
        raise ValueError(
            "No transactions found in the 180-day observation period."
        )

    # Calculate revenue
    observation_df["Revenue"] = (
        observation_df["Quantity"] *
        observation_df["Price"]
    )

    # Customer-level features
    churn_features_df = observation_df.groupby(
        "Customer ID"
    ).agg(
        Last_Purchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum")
    )

    # Recency
    churn_features_df["Recency"] = (
        cutoff_date -
        churn_features_df["Last_Purchase"]
    ).dt.days

    # Average Order Value
    churn_features_df["Average_Order_Value"] = (
        churn_features_df["Monetary"] /
        churn_features_df["Frequency"]
    )

    churn_features_df = churn_features_df.drop(
        columns=["Last_Purchase"]
    )

    return churn_features_df, cutoff_date

# ============================================================
# SALES FORECAST DATA PREPARATION
# ============================================================

def prepare_sales_forecast(df, forecast_model):

    required_columns = [
        "InvoiceDate",
        "Quantity",
        "Price"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.copy()

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce"
    )

    df["Quantity"] = pd.to_numeric(
        df["Quantity"],
        errors="coerce"
    )

    df["Price"] = pd.to_numeric(
        df["Price"],
        errors="coerce"
    )

    df.dropna(
        subset=["InvoiceDate", "Quantity", "Price"],
        inplace=True
    )

    # Keep genuine sales only
    df = df[
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    if df.empty:
        raise ValueError("No valid sales transactions found.")

    # Calculate revenue
    df["Revenue"] = df["Quantity"] * df["Price"]

    # Monthly revenue
    monthly_revenue = (
        df.groupby(
            df["InvoiceDate"].dt.to_period("M")
        )["Revenue"]
        .sum()
        .sort_index()
    )

    # Exclude the latest month because it may be incomplete
    monthly_revenue = monthly_revenue.iloc[:-1]

    # This model was trained on Dec 2009 - Nov 2011
    expected_months = pd.period_range(
        start="2009-12",
        end="2011-11",
        freq="M"
    )

    if not monthly_revenue.index.equals(expected_months):
        raise ValueError(
            "This forecasting model requires 24 consecutive "
            "monthly observations from December 2009 to "
            "November 2011. The uploaded dataset does not "
            "match that training period."
        )

    # Historical data
    historical_df = monthly_revenue.reset_index()

    historical_df.columns = [
        "Month",
        "Revenue"
    ]

    historical_df["Month"] = (
        historical_df["Month"].dt.to_timestamp()
    )

    # Future six months
    future_dates = pd.date_range(
        start=expected_months[-1].to_timestamp()
        + pd.offsets.MonthBegin(1),
        periods=6,
        freq="MS"
    )

    future_df = pd.DataFrame({
        "Month": future_dates
    })

    future_df["Time_Index"] = range(24, 30)

    future_df["Month_Number"] = (
        future_df["Month"].dt.month
    )

    future_df["Month_Sin"] = (
        np.sin(2 * np.pi * future_df["Month_Number"] / 12)
    )

    future_df["Month_Cos"] = (
        np.cos(2 * np.pi * future_df["Month_Number"] / 12)
    )

    # Exact model input features
    future_X = future_df[
        ["Time_Index", "Month_Sin", "Month_Cos"]
    ]

    # Generate predictions
    future_df["Forecast_Revenue"] = (
        forecast_model.predict(future_X)
    )

    return historical_df, future_df

# ============================================================
# LOAD DEFAULT RFM DATA
# ============================================================

rfm_df = None

try:
    rfm_df = pd.read_csv(
        r"C:\aiml\smartcustomerintelligence\rfm_with_clusters.csv"
    )
except FileNotFoundError:
    pass
except Exception as e:
    st.warning(f"Unable to load default RFM data: {e}")



# ============================================================
# PAGE 1 - DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.markdown(
        '<div class="main-title">Smart Customer Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-Powered Customer Analytics and Business Intelligence</div>',
        unsafe_allow_html=True
    )

    # DATASET STATUS MESSAGE

    st.divider()

    if uploaded_file is None:

        st.info(
            "📂 Please upload your CSV or Excel dataset using "
            "the sidebar to process your data and explore "
            "the dashboard insights."
        )

    else:

        st.success(
            f"📁 Uploaded Dataset: {uploaded_file.name}"
        )

    st.header("Business Overview")

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{len(rfm_df):,}" if rfm_df is not None else "Not Available"
    )

    if rfm_df is not None and "Segment" in rfm_df.columns:

        col2.metric(
            "Customer Segments",
            rfm_df["Segment"].nunique()
        )

    else:

        col2.metric("Customer Segments", "Not Available")

    col3.metric("ML Modules", "4")

    col4.metric(
        "Dataset",
        uploaded_file.name if uploaded_file is not None
        else "Not Uploaded"
    )

    st.divider()

    st.subheader("Welcome to Smart Customer Intelligence")

    st.write(
        "Transform business transaction data into actionable "
        "customer insights using Machine Learning."
    )

    # MODULE OVERVIEW

    st.subheader("Explore Your ML Modules")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 👥 Customer Segmentation")

            st.write(
                "Identify valuable customers using RFM analysis "
                "and KMeans clustering."
            )

            st.caption("RFM Analysis | KMeans | Customer Groups")

        with st.container(border=True):

            st.markdown("### 📉 Churn Prediction")

            st.write(
                "Identify customers who may stop purchasing "
                "and understand their churn risk."
            )

            st.caption("Classification | Customer Retention")

    with col2:

        with st.container(border=True):

            st.markdown("### 📈 Sales Forecasting")

            st.write(
                "Analyse historical revenue and forecast "
                "future sales trends."
            )

            st.caption("Time Series | Revenue Forecasting")

        with st.container(border=True):

            st.markdown("### 🛒 Product Recommendation")

            st.write(
                "Recommend relevant products based on "
                "customer purchasing behaviour."
            )

            st.caption("Collaborative Filtering | KNN")

    st.divider()

    st.info(
        "Use the Navigation menu in the sidebar to explore "
        "each module separately."
    )
# ============================================================
# PAGE 2 - DATA UPLOAD
# ============================================================

elif page == "Data Upload":

    st.markdown(
        '<div class="main-title">Data Upload & Processing</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload, preview and prepare your business dataset</div>',
        unsafe_allow_html=True
    )

    st.divider()

    if uploaded_file is None:

        st.info(
            "Choose a CSV or Excel file using the uploader "
            "in the sidebar to get started."
        )

    else:

        # Read file bytes only after confirming a file was uploaded.
        file_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name

        st.subheader("📁 Uploaded Dataset")

        col1, col2 = st.columns(2)

        col1.metric("File Name", file_name)

        col2.metric(
            "File Size",
            f"{uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        st.divider()

        # Preview
        if st.button("👁️ Preview Dataset", type="secondary"):

            try:
                with st.spinner("Reading dataset preview..."):

                    preview_df = preview_uploaded_file(
                        file_bytes,
                        file_name
                    )

                    st.session_state["preview_df"] = preview_df
                    st.session_state["preview_file"] = file_name

            except Exception as e:
                st.error(f"Unable to preview this file: {e}")

        # Display preview for the currently selected file.
        if st.session_state.get("preview_file") == file_name:

            preview_df = st.session_state.get("preview_df")

            if preview_df is not None:

                st.subheader("Dataset Preview")

                st.dataframe(
                    preview_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Showing the first 10 rows. "
                    "The complete dataset will be loaded after confirmation."
                )

                # Process only after preview is available.
                if st.button("⚙️ Process Dataset", type="primary"):

                    try:
                        with st.spinner("Processing complete dataset..."):

                            processed_df = process_uploaded_file(
                                file_bytes,
                                file_name
                            )

                            original_rows = len(processed_df)

                            processed_df.columns = (
                                processed_df.columns.astype(str).str.strip()
                            )

                            processed_df.dropna(
                                how="all",
                                inplace=True
                            )

                            duplicate_count = int(
                                processed_df.duplicated().sum()
                            )

                            processed_df.drop_duplicates(
                                inplace=True
                            )

                            removed_rows = original_rows - len(processed_df)

                            st.session_state["processed_df"] = processed_df
                            st.session_state["processed_file"] = file_name
                            st.session_state["processing_complete"] = True
                            st.session_state["duplicate_count"] = duplicate_count
                            st.session_state["removed_rows"] = removed_rows

                        st.success("Dataset processing completed!")
                        st.rerun()

                    except Exception as e:
                        st.error(f"Unable to process this file: {e}")

        else:
            st.info("Click **Preview Dataset** to inspect the first 10 rows.")

        # Processing results are shown only for the currently selected file.
        if (
            st.session_state.get("processing_complete", False)
            and st.session_state.get("processed_file") == file_name
        ):

            processed_df = st.session_state["processed_df"]

            st.divider()
            st.subheader("✅ Processing Results")

            col1, col2, col3 = st.columns(3)

            col1.metric("Processed Rows", f"{len(processed_df):,}")

            col2.metric("Total Columns", processed_df.shape[1])

            col3.metric(
                "Duplicates Removed",
                f"{st.session_state.get('duplicate_count', 0):,}"
            )

            st.dataframe(
                processed_df.head(10),
                use_container_width=True,
                hide_index=True
            )

            csv_data = processed_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download Processed CSV",
                data=csv_data,
                file_name="processed_customer_data.csv",
                mime="text/csv"
            )


# ============================================================
# PAGE 3 - CUSTOMER SEGMENTATION
# ============================================================

elif page == "Customer Segmentation":

    st.markdown(
        '<div class="main-title">Customer Segmentation</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understand customer behaviour using RFM Analysis and Machine Learning</div>',
        unsafe_allow_html=True
    )

    st.divider()

    required_columns = [
        "Segment",
        "Recency",
        "Frequency",
        "Monetary"
    ]

    missing_columns = (
        required_columns
        if rfm_df is None
        else [
            col for col in required_columns
            if col not in rfm_df.columns
        ]
    )

    if missing_columns:

        st.error(
            "This page requires a prepared RFM dataset. "
            f"Missing columns: {', '.join(missing_columns)}"
        )

    else:

        # KPI CARDS

        total_customers = len(rfm_df)

        total_segments = rfm_df["Segment"].nunique()

        avg_recency = rfm_df["Recency"].mean()

        avg_frequency = rfm_df["Frequency"].mean()

        avg_monetary = rfm_df["Monetary"].mean()

        col1, col2, col3, col4, col5 = st.columns(5)

        col1.metric("Total Customers", f"{total_customers:,}")

        col2.metric("Segments", total_segments)

        col3.metric("Avg Recency", f"{avg_recency:.1f} days")

        col4.metric("Avg Frequency", f"{avg_frequency:.1f}")

        col5.metric("Avg Monetary", f"£{avg_monetary:,.0f}")

        st.divider()

        # SEGMENT DISTRIBUTION

        st.subheader("Customer Segment Distribution")

        segment_counts = (
            rfm_df["Segment"]
            .value_counts()
            .reset_index()
        )

        segment_counts.columns = ["Segment", "Customers"]

        segment_colors = {
            "Champion Customer": "#0D9488",
            "Champions": "#0D9488",
            "Loyal Customer": "#2563EB",
            "Loyal": "#2563EB",
            "Potential Customer": "#38BDF8",
            "Potential": "#38BDF8",
            "At Risk": "#F59E0B",
            "Lost": "#EF4444",
            "Customer Lost": "#EF4444"
        }

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                segment_counts,
                names="Segment",
                values="Customers",
                hole=0.55,
                color="Segment",
                color_discrete_map=segment_colors
            )

            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font_color="#172554",
                legend_title_text="Customer Segment"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.bar(
                segment_counts,
                x="Segment",
                y="Customers",
                color="Segment",
                color_discrete_map=segment_colors,
                text_auto=True
            )

            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                showlegend=False,
                font_color="#172554",
                xaxis_title="Customer Segment",
                yaxis_title="Number of Customers"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        # CUSTOMER DETAILS

        st.subheader("Customer Details")

        selected_segment = st.selectbox(
            "Filter by Customer Segment",
            ["All"] + sorted(
                rfm_df["Segment"].dropna().unique().tolist()
            )
        )

        if selected_segment == "All":

            filtered_df = rfm_df.copy()

        else:

            filtered_df = rfm_df[
                rfm_df["Segment"] == selected_segment
            ]

        st.write(f"Customers found: {len(filtered_df):,}")

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        # SEGMENT BUSINESS INSIGHTS

        st.subheader("Segment Business Insights")

        segment_summary = rfm_df.groupby("Segment").agg(
            Customers=("Segment", "count"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Monetary=("Monetary", "mean")
        ).round(2)

        st.dataframe(
            segment_summary,
            use_container_width=True
        )


# ============================================================
# PAGE 4 - CHURN PREDICTION
# ============================================================

elif page == "Churn Prediction":

    st.markdown(
        '<div class="main-title">Customer Churn Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Identify customers at risk of leaving using Machine Learning'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.header("Customer Churn Analysis")

    # Check processed dataset
    if (
        "processed_df" not in st.session_state
        or st.session_state.get("processed_df") is None
    ):

        st.warning(
            "Please upload and process a transaction-level "
            "CSV or Excel dataset from the Data Upload page first."
        )

    else:

        try:

            # Load trained model
            churn_model, churn_scaler, churn_feature_names = (
                load_churn_models()
            )

            # Prepare customer features
            churn_features_df, cutoff_date = (
                prepare_churn_features(
                    st.session_state["processed_df"]
                )
            )

            # Select features in exact training order
            x_churn = churn_features_df[
                churn_feature_names
            ]

            # Scale features
            x_churn_scaled = churn_scaler.transform(
                x_churn
            )

            # Predict churn probabilities
            churn_probabilities = churn_model.predict_proba(
                x_churn_scaled
            )

            churn_class_index = list(
                churn_model.classes_
            ).index(1)

            churn_features_df["Churn_Probability"] = (
                churn_probabilities[:, churn_class_index]
            )

            # Classify risk
            churn_features_df["Churn_Risk"] = (
                churn_features_df["Churn_Probability"].apply(
                    lambda probability:
                        "High Risk" if probability >= 0.50
                        else "Medium Risk" if probability >= 0.25
                        else "Low Risk"
                )
            )

            # Prediction at the evaluated 0.25 threshold
            churn_features_df["Predicted_Churn"] = (
                churn_features_df["Churn_Probability"] >= 0.25
            ).astype(int)

            st.success("Churn predictions generated successfully!")

            st.caption(
                f"Prediction cutoff date: {cutoff_date.date()} | "
                f"Observation period: 180 days"
            )

            # KPI metrics
            total_customers = len(churn_features_df)

            high_risk = (
                churn_features_df["Churn_Risk"] == "High Risk"
            ).sum()

            medium_risk = (
                churn_features_df["Churn_Risk"] == "Medium Risk"
            ).sum()

            low_risk = (
                churn_features_df["Churn_Risk"] == "Low Risk"
            ).sum()

            predicted_churn = (
                churn_features_df["Predicted_Churn"] == 1
            ).sum()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Customers Analysed",
                f"{total_customers:,}"
            )

            col2.metric(
                "High Risk",
                f"{high_risk:,}"
            )

            col3.metric(
                "Medium Risk",
                f"{medium_risk:,}"
            )

            col4.metric(
                "Low Risk",
                f"{low_risk:,}"
            )

            st.divider()

            # Risk distribution
            st.subheader("Customer Churn Risk Distribution")

            risk_counts = (
                churn_features_df["Churn_Risk"]
                .value_counts()
                .reindex(
                    ["High Risk", "Medium Risk", "Low Risk"],
                    fill_value=0
                )
                .reset_index()
            )

            risk_counts.columns = [
                "Risk Level",
                "Customers"
            ]

            col1, col2 = st.columns(2)

            with col1:

                fig = px.pie(
                    risk_counts,
                    names="Risk Level",
                    values="Customers",
                    hole=0.55,
                    color="Risk Level",
                    color_discrete_map={
                        "High Risk": "#EF4444",
                        "Medium Risk": "#F59E0B",
                        "Low Risk": "#0D9488"
                    }
                )

                fig.update_layout(
                    paper_bgcolor="white",
                    font_color="#172554"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:

                fig = px.bar(
                    risk_counts,
                    x="Risk Level",
                    y="Customers",
                    color="Risk Level",
                    text_auto=True,
                    color_discrete_map={
                        "High Risk": "#EF4444",
                        "Medium Risk": "#F59E0B",
                        "Low Risk": "#0D9488"
                    }
                )

                fig.update_layout(
                    paper_bgcolor="white",
                    font_color="#172554",
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.divider()

            # Customer predictions
            st.subheader("Individual Customer Churn Predictions")

            display_df = churn_features_df.reset_index()

            display_df = display_df.rename(
                columns={"Customer ID": "Customer_ID"}
            )

            display_df["Churn_Probability"] = (
                display_df["Churn_Probability"] * 100
            ).round(2)

            display_df = display_df.sort_values(
                "Churn_Probability",
                ascending=False
            )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            # Download predictions
            csv_data = display_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Churn Predictions",
                data=csv_data,
                file_name="customer_churn_predictions.csv",
                mime="text/csv"
            )

            st.info(
                f"At the 0.25 classification threshold, "
                f"{predicted_churn:,} customers are predicted "
                f"to be at risk of churn."
            )

            st.caption(
                "Note: Churn is an inactivity-based proxy derived "
                "from historical transactions. These predictions "
                "are estimates, not confirmed customer departures."
            )

        except Exception as e:

            st.error(
                f"Unable to generate churn predictions: {e}")

# ============================================================
# PAGE 5 - SALES FORECASTING
# ============================================================

elif page == "Sales Forecasting":

    st.markdown(
        '<div class="main-title">Sales Revenue Forecasting</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Analyse historical revenue and forecast future sales'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.header("Revenue Forecast Analysis")

    if (
        "processed_df" not in st.session_state
        or st.session_state.get("processed_df") is None
    ):

        st.warning(
            "Please upload and process your dataset "
            "from the Data Upload page first."
        )

    else:

        try:

            # Load trained model
            forecast_model = load_forecast_model()

            # Prepare historical and future data
            historical_df, future_df = prepare_sales_forecast(
                st.session_state["processed_df"],
                forecast_model
            )

            st.success(
                "Sales forecasting completed successfully!"
            )

            # KPI calculations
            latest_revenue = historical_df["Revenue"].iloc[-1]

            next_month_revenue = (
                future_df["Forecast_Revenue"].iloc[0]
            )

            total_forecast = (
                future_df["Forecast_Revenue"].sum()
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Latest Monthly Revenue",
                f"£{latest_revenue:,.0f}"
            )

            col2.metric(
                "Next Month Forecast",
                f"£{next_month_revenue:,.0f}"
            )

            col3.metric(
                "6-Month Forecast Revenue",
                f"£{total_forecast:,.0f}"
            )

            st.divider()

            # Historical revenue chart
            st.subheader("Historical Monthly Revenue")

            historical_chart = px.line(
                historical_df,
                x="Month",
                y="Revenue",
                markers=True,
                title="Monthly Revenue Trend"
            )

            historical_chart.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font_color="#172554",
                xaxis_title="Month",
                yaxis_title="Revenue (£)"
            )

            st.plotly_chart(
                historical_chart,
                use_container_width=True
            )

            st.divider()

            # Future forecast chart
            st.subheader("Future Revenue Forecast")

            future_chart = px.line(
                future_df,
                x="Month",
                y="Forecast_Revenue",
                markers=True,
                title="Next 6 Months Revenue Forecast"
            )

            future_chart.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font_color="#172554",
                xaxis_title="Forecast Month",
                yaxis_title="Predicted Revenue (£)"
            )

            st.plotly_chart(
                future_chart,
                use_container_width=True
            )

            st.divider()

            # Forecast results table
            st.subheader("Monthly Forecast Details")

            forecast_display = future_df[
                ["Month", "Forecast_Revenue"]
            ].copy()

            forecast_display["Month"] = (
                forecast_display["Month"].dt.strftime("%B %Y")
            )

            forecast_display["Forecast_Revenue"] = (
                forecast_display["Forecast_Revenue"].round(2)
            )

            forecast_display.columns = [
                "Forecast Month",
                "Predicted Revenue (£)"
            ]

            st.dataframe(
                forecast_display,
                use_container_width=True,
                hide_index=True
            )

            # Download forecast
            forecast_csv = forecast_display.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Sales Forecast",
                data=forecast_csv,
                file_name="sales_revenue_forecast.csv",
                mime="text/csv"
            )

            st.info(
                "This forecast uses your previously trained "
                "Random Forest model and historical monthly "
                "revenue patterns."
            )

            st.caption(
                "Forecasts are experimental estimates based on "
                "24 months of historical data. Actual future "
                "revenue may differ significantly."
            )

        except Exception as e:

            st.error(
                f"Unable to generate sales forecast: {e}"
            )

# ============================================================
# PAGE 6 - PRODUCT RECOMMENDATION
# ============================================================

elif page == "Product Recommendation":

    st.markdown(
        '<div class="main-title">Product Recommendation System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Discover relevant products using Item-Based Collaborative Filtering'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.header("Personalized Product Recommendations")

    if not RECOMMENDATION_AVAILABLE:

        st.warning(
            "The Product Recommendation model is not available "
            "in this deployment."
        )

        st.info(
            "Customer segmentation, churn prediction and sales "
            "forecasting remain available. The recommendation "
            "model requires a separate model file."
        )

    else:

        st.write(
            "Enter a Customer ID to discover products "
            "recommended based on their previous purchases."
        )

        col1, col2 = st.columns([2, 1])

        with col1:
            customer_id_input = st.text_input(
                "Customer ID",
                placeholder="Example: 12347"
            )

        with col2:
            top_n = st.selectbox(
                "Number of recommendations",
                [5, 10, 15, 20],
                index=1
            )

        if st.button(
            "Get Recommendations",
            type="primary",
            use_container_width=True
        ):

            if not customer_id_input.strip():

                st.warning("Please enter a Customer ID.")

            else:

                try:

                    customer_id = float(
                        customer_id_input.strip()
                    )

                    if not customer_id.is_integer():
                        raise ValueError(
                            "Customer ID must be a whole number."
                        )

                    customer_id = int(customer_id)

                    recommendations = recommend_products(
                        customer_id,
                        top_n=top_n
                    )

                    if recommendations is None or recommendations.empty:

                        st.warning(
                            "No recommendations available for this "
                            "Customer ID. Check whether the customer "
                            "exists in the model's training data."
                        )

                    else:

                        st.success(
                            "Product recommendations generated successfully!"
                        )

                        st.subheader(
                            f"Top {len(recommendations)} Recommended Products"
                        )

                        result_df = recommendations.reset_index()

                        if "Recommendation_Score" in result_df.columns:

                            result_df["Recommendation_Score"] = (
                                result_df["Recommendation_Score"].round(4)
                            )

                        st.dataframe(
                            result_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        csv_data = result_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Recommendations",
                            data=csv_data,
                            file_name=f"recommendations_{customer_id}.csv",
                            mime="text/csv"
                        )

                except ValueError as e:

                    st.error(str(e))

                except Exception as e:

                    st.error(
                        f"Unable to generate recommendations: {e}"
                    )

        st.divider()

        st.info(
            "This system uses item-based collaborative filtering. "
            "It identifies products similar to those purchased "
            "by a customer and excludes products they have already purchased."
        )
