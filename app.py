
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Page configuration
st.set_page_config(
    page_title="Shop Customer Grouping",
    page_icon="🛍️",
    layout="wide"
)

# Application title
st.title("Shop Customer Grouping")

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    ["Overview", "Customer Analysis", "Customer Segmentation", "About Project"]
)

st.write("Customer Data Analysis and Segmentation Dashboard")


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

# Load customer shopping dataset
df = pd.read_csv("customer_shopping_data.csv")

# Calculate transaction spending
df["total_spending"] = df["quantity"] * df["price"]


# --------------------------------------------------
# CUSTOMER-LEVEL DATA AGGREGATION
# --------------------------------------------------

# Group transactions by customer
customer_data = df.groupby("customer_id").agg(
    age=("age", "first"),
    total_spending=("total_spending", "sum"),
    total_quantity=("quantity", "sum")
).reset_index()


# --------------------------------------------------
# K-MEANS MODEL DEVELOPMENT
# --------------------------------------------------

# Select features for clustering
features = customer_data[
    ["age", "total_spending", "total_quantity"]
]


# Cache the trained model to avoid unnecessary retraining
@st.cache_resource
def train_model(data):

    # Standardize customer features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(data)

    # Initialize K-Means with four clusters
    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    # Train model and assign customers to clusters
    clusters = kmeans.fit_predict(scaled_features)

    return scaler, kmeans, clusters


# Train and retrieve the cached model
scaler, kmeans, clusters = train_model(features)

# Assign cluster numbers to customers
customer_data["Cluster"] = clusters


# --------------------------------------------------
# CUSTOMER GROUP LABELS
# --------------------------------------------------

# Assign descriptive names to the four clusters
cluster_names = {
    0: "Low-Spending Customers",
    1: "Regular-Spending Customers",
    2: "Older Moderate-Spending Customers",
    3: "High-Spending Customers"
}

# Convert cluster numbers into readable names
customer_data["Customer Group"] = (
    customer_data["Cluster"].map(cluster_names)
)


# --------------------------------------------------
# OVERVIEW SECTION
# --------------------------------------------------

if page == "Overview":

    st.subheader("Dataset Overview")

    # Display important dataset statistics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", len(df))

    col2.metric(
        "Unique Customers",
        df["customer_id"].nunique()
    )

    col3.metric(
        "Total Revenue",
        f"{df['total_spending'].sum():,.2f}"
    )

    # Display the first ten shopping records
    st.subheader("Customer Shopping Records")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# --------------------------------------------------
# CUSTOMER ANALYSIS SECTION
# --------------------------------------------------

elif page == "Customer Analysis":

    st.subheader("Customer Analysis")

    # Customer Age Distribution
    st.write("### Customer Age Distribution")

    fig, ax = plt.subplots()

    sns.histplot(
        data=df,
        x="age",
        bins=20,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Customer Age")
    ax.set_ylabel("Number of Transactions")

    st.pyplot(fig)
    plt.close(fig)


    # Spending by Product Category
    st.write("### Spending by Product Category")

    category_spending = df.groupby("category")[
        "total_spending"
    ].sum()

    fig, ax = plt.subplots()

    category_spending.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Product Category")
    ax.set_ylabel("Total Spending")
    ax.tick_params(axis="x", rotation=45)

    st.pyplot(fig)
    plt.close(fig)


    # Shopping Quantity by Gender
    st.write("### Shopping Quantity by Gender")

    gender_quantity = df.groupby("gender")[
        "quantity"
    ].sum()

    fig, ax = plt.subplots()

    gender_quantity.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Gender")
    ax.set_ylabel("Total Quantity Purchased")

    st.pyplot(fig)
    plt.close(fig)

    # TOTAL SPENDING BY AGE GROUP

    st.write("### Total Spending by Age Group")

    df["Age Group"] = pd.cut(
        df["age"],
        bins=[0, 20, 30, 40, 50, 60, 100],
        labels=[
            "Below 20",
            "20-30",
            "31-40",
            "41-50",
            "51-60",
            "Above 60"
        ]
    )

    age_spending = df.groupby(
        "Age Group",
        observed=False
    )["total_spending"].sum()

    fig, ax = plt.subplots()

    age_spending.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Age Group")
    ax.set_ylabel("Total Spending")
    ax.set_title("Total Spending Across Age Groups")

    st.pyplot(fig)
    plt.close(fig)



    # CUSTOMER SPENDING CORRELATION

    st.write("### Customer Spending Correlation")

    correlation_data = customer_data[
        ["age", "total_quantity", "total_spending"]
    ]

    correlation = correlation_data.corr()

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Relationship Between Customer Features")

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# CUSTOMER SEGMENTATION SECTION
# --------------------------------------------------

# --------------------------------------------------
# CUSTOMER SEGMENTATION SECTION
# --------------------------------------------------

elif page == "Customer Segmentation":

    st.subheader("Customer Segmentation")

    # CUSTOMER SEGMENTATION KEY METRICS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{len(customer_data):,}"
    )

    col2.metric(
        "Customer Groups",
        customer_data["Cluster"].nunique()
    )

    col3.metric(
        "Average Customer Age",
        f"{customer_data['age'].mean():.1f}"
    )

    col4.metric(
        "Average Customer Spending",
        f"{customer_data['total_spending'].mean():,.2f}"
    )

    # Count customers in each group

    cluster_counts = (
        customer_data["Customer Group"]
        .value_counts()
        .reindex(cluster_names.values(), fill_value=0)
    )

    # Display customer distribution

    st.write("### Customer Distribution")

    st.bar_chart(cluster_counts)

    # Calculate average characteristics of each group

    st.write("### Customer Group Summary")

    cluster_summary = customer_data.groupby(
        "Customer Group"
    ).agg(
        average_age=("age", "mean"),
        average_spending=("total_spending", "mean"),
        average_quantity=("total_quantity", "mean"),
        customer_count=("customer_id", "count")
    ).round(2)

    # Display the summary table

    st.dataframe(
        cluster_summary,
        width="stretch"
    )

    # Display the number of customer groups

    st.write("### Number of Customer Groups")

    st.metric(
        "Total Groups Identified",
        customer_data["Cluster"].nunique()
    )

    # CUSTOMER CLUSTER SCATTER PLOT

    st.write("### Customer Segmentation Visualization")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=customer_data,
        x="age",
        y="total_spending",
        hue="Customer Group",
        palette="viridis",
        alpha=0.6,
        ax=ax
    )

    ax.set_xlabel("Customer Age")
    ax.set_ylabel("Total Spending")
    ax.set_title("Customer Groups Based on Age and Spending")

    ax.legend(
        title="Customer Groups",
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    st.pyplot(fig)
    plt.close(fig)

    # DISPLAY INDIVIDUAL CUSTOMER GROUPS

    st.write("### K-Means Customer Groups")

    selected_group = st.selectbox(
        "Select a customer group",
        ["All Groups"] + list(cluster_names.values())
    )

    if selected_group == "All Groups":
        filtered_customers = customer_data
    else:
        filtered_customers = customer_data[
            customer_data["Customer Group"] == selected_group
        ]

    st.dataframe(
        filtered_customers[
            [
                "customer_id",
                "age",
                "total_spending",
                "total_quantity",
                "Customer Group"
            ]
        ],
        width="stretch"
    )

    st.write(
        f"Customers displayed: {len(filtered_customers):,}"
    )


    # --------------------------------------------------
# ABOUT PROJECT SECTION
# --------------------------------------------------

elif page == "About Project":

    st.subheader("About Shop Customer Grouping")

    st.write("""
    Shop Customer Grouping is a machine learning project
    designed to analyze shopping behavior and group customers
    based on their characteristics.
    """)

    st.write("### Project Objectives")

    st.markdown("""
    - Analyze customer shopping behavior.
    - Identify patterns in customer spending.
    - Group customers based on age, spending, and quantity purchased.
    - Provide useful insights for business decision-making.
    """)

    st.write("### Machine Learning Algorithm")

    st.write("""
    K-Means Clustering was used to divide customers into
    four groups based on their shopping characteristics.
    """)

    st.write("### Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Streamlit
    """)

    st.write("### Model Evaluation")

    st.metric("Number of Clusters", 4)

    st.write("""
    Silhouette Score: 0.348

    This indicates some separation between the customer groups,
    although the clusters are not perfectly separated.
    """)
