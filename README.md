# shop-customer-grouping

# 🛍️ Shop Customer Grouping

### Customer Data Analysis and Machine Learning-Based Segmentation



## 📌 Project Overview

Shop Customer Grouping is a machine learning project designed to analyze shopping behavior and group customers based on similarities in their characteristics and purchasing activities.

The project uses **K-Means Clustering**, an unsupervised machine learning algorithm, to identify customer segments based on age, total spending, and total quantity purchased.

The resulting customer groups help businesses better understand their customers, identify spending patterns, and make informed business decisions.

## 🚀 Live Dashboard

Explore the deployed application:

[**Open Shop Customer Grouping Dashboard**](https://shop-customer-grouping-dvkxbwdrfuwcxfk5wnrjs8.streamlit.app/)
https://colab.research.google.com/drive/1XDUwIcoNWd3WgMcvpysGm5SxxvkSzOI3?usp=sharing

## 🎯 Project Objectives

- Analyze customer shopping behavior.
- Explore relationships between customer age, spending, and purchase quantity.
- Identify different customer spending patterns.
- Apply K-Means clustering to group similar customers.
- Visualize customer segments through an interactive dashboard.
- Provide useful insights that can support business decision-making.

##  Dataset Description

The project uses the Customer Shopping Dataset obtained from Kaggle.

The dataset contains 99,457 shopping transaction records and 10 original columns.

### Dataset Features

| Column         | Description                    |
| -------------- | ------------------------------ |
| invoice_no     | Unique invoice number          |
| customer_id    | Customer identification number |
| gender         | Customer gender                |
| age            | Customer age                   |
| category       | Purchased product category     |
| quantity       | Number of products purchased   |
| price          | Product price                  |
| payment_method | Payment method used            |
| invoice_date   | Date of transaction            |
| shopping_mall  | Shopping mall location         |

Additional features, including total spending, were derived during data preparation.

## 🧹 Data Preparation

The following preparation steps were performed:

- Dataset inspection and exploration.
- Identification and handling of missing or inconsistent values.
- Data type validation.
- Creation of a total spending feature using quantity multiplied by price.
- Aggregation of transaction records into customer-level records.
- Selection of relevant features for clustering.
- Feature standardization using StandardScaler.

## 📈 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer shopping patterns and relationships between variables.

The analysis focused on:

1. **Age and Total Spending:** Examining whether customer age is related to spending.
2. **Quantity and Total Spending:** Investigating the relationship between the number of products purchased and total spending.
3. **Customer Distribution:** Understanding the distribution of customer ages and purchasing activities.
4. **Correlation Analysis:** Examining relationships between selected numerical variables.

### Key Findings

- The correlation between age and total spending was approximately **0.03**, indicating almost no linear relationship.
- The correlation between quantity purchased and total spending was approximately **0.461**, indicating a moderate positive relationship.

##  Machine Learning Model

### K-Means Clustering

K-Means was selected because it is an unsupervised machine learning algorithm that groups data points based on similarities in their features.

The model uses three customer-level features:

- Age
- Total Spending
- Total Quantity Purchased

### Model Configuration

| Parameter                 | Value          |
| ------------------------- | -------------- |
| Algorithm                 | K-Means        |
| Number of clusters        | 4              |
| Random State              | 42             |
| Number of Initializations | 10             |
| Scaling Method            | StandardScaler |

### Customer Segments

The model identified four customer groups:

1. **Low-Spending Customers:** Customers with relatively low total spending.
2. **Regular-Spending Customers:** Customers with moderate spending and purchasing activity.
3. **Older Moderate-Spending Customers:** A group characterized by a higher average age and moderate spending.
4. **High-Spending Customers:** Customers with significantly higher average spending.

## 📉 Model Evaluation

The Silhouette Score was used to evaluate the quality of the clustering.

**Silhouette Score: 0.348**

This indicates some separation between the identified customer groups, although there is room for improvement.

## 📊 Dashboard Features

The Streamlit dashboard provides four main sections:

### 1. Overview

- Total transaction records.
- Number of unique customers.
- Total revenue.
- Dataset preview.

### 2. Customer Analysis

- Customer age distribution.
- Spending by product category.
- Quantity purchased by gender.
- Total spending by age group.
- Correlation heatmap.

### 3. Customer Segmentation

- Distribution of customer groups.
- Customer group summary.
- Average customer age.
- Average spending.
- Average quantity purchased.
- Customer count per group.
- Individual cluster filtering.

### 4. About Project

- Project description.
- Objectives.
- Machine learning methodology.
- Technologies used.
- Model evaluation results.


## 🛠️ Technologies Used

- **Python** – Main programming language.
- **Google Colab** – Dataset inspection, cleaning, EDA, preprocessing, model development and evaluation.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical operations.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical visualization.
- **Scikit-learn** – Data preprocessing and machine learning.
- **VS Code** – Local application development.
- **Streamlit** – Interactive dashboard development.
- **Git and GitHub** – Version control and project hosting.
## 📁 Project Structure

```text
shop-customer-grouping/
│
├── app.py
├── customer_shopping_data.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

To run the project locally:

### 1. Clone the repository
bash
git clone https://github.com/oluwatimilehin-2025/shop-customer-grouping.git


### 2. Navigate into the project directory

bash
cd shop-customer-grouping


### 3. Install dependencies

bash
pip install -r requirements.txt


### 4. Run the application

bash
streamlit run app.py




## 👥 Project Contributors

This project was developed collaboratively

**Contributors:**

1. OLADOKUN OLUWATIMILEHIN SAMUEL -- APP development,Data pre-processing , K-means model development 
2.UGWU MUNA IVAN---Data analysis,visualization ,Model evaluation 
3.OKAFOR DALUCHI KIZITO----Data inspection,cleaning 
4. WODU PRAISE CHIZINOROM----Dataset preparation and planning 
5.OKORIE SAMUEL CHINONSO
6. OKECHUKWU-ADAMA HILLARY EKPEREBUIKEM
7.OWEKA PRAISE CHUKWEBUKE
8. SAMUEL FELIX CHUKWUNONSO
9. UGO-OKOYE UGOCHUKWU HUGO
10. UMOH ANYIEBIEDAWASI ODUDU
11.ZUBERU SOLOMON





The Shop Customer Grouping project demonstrates how machine learning can be applied to customer shopping data to identify meaningful customer segments.

Through data analysis, visualization, and K-Means clustering, the project provides insights into customer spending patterns and purchasing behavior.

The interactive Streamlit dashboard makes these findings accessible and easier to understand.

---
Dataset; kaggle
**Project:** Shop Customer Grouping
**Machine Learning Technique:** K-Means Clustering
**Deployment:** Streamlit Community Cloud
**Repository:** [GitHub](https://github.com/oluwatimilehin-2025/shop-customer-grouping)
