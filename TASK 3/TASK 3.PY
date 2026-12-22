
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"

df = pd.read_excel(url)

print("Dataset Loaded Successfully!")

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nDataset Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

df = df.dropna(subset=['CustomerID', 'Description'])

df = df.drop_duplicates()

df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

df['Revenue'] = df['Quantity'] * df['UnitPrice']

df['Year'] = df['InvoiceDate'].dt.year

df['Month'] = df['InvoiceDate'].dt.month

df['Month_Name'] = df['InvoiceDate'].dt.strftime('%B')

df['Day'] = df['InvoiceDate'].dt.day

df['Day_Name'] = df['InvoiceDate'].dt.day_name()

df['CustomerID'] = df['CustomerID'].astype(int)

print("\nCleaned Dataset:")
print(df.head())

print("\nTotal Revenue:")
print(df['Revenue'].sum())

print("\nTop 10 Products:")
print(df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10))

print("\nTop 10 Customers:")
print(df.groupby('CustomerID')['Revenue'].sum().sort_values(ascending=False).head(10))

print("\nCountry Wise Revenue:")
print(df.groupby('Country')['Revenue'].sum().sort_values(ascending=False).head(10))

monthly_sales = df.groupby(['Year', 'Month'])['Revenue'].sum().reset_index()

print("\nMonthly Sales Trend:")
print(monthly_sales)

sales_pivot = pd.pivot_table(
    df,
    values='Revenue',
    index='Country',
    columns='Year',
    aggfunc='sum',
    fill_value=0
)

print("\nSales Pivot Table:")
print(sales_pivot.head(10))

customer_sales = df.groupby('CustomerID').agg(
    Total_Spending=('Revenue', 'sum'),
    Total_Orders=('InvoiceNo', 'nunique'),
    Total_Quantity=('Quantity', 'sum')
).reset_index()

customer_sales['Customer_Segment'] = pd.cut(
    customer_sales['Total_Spending'],
    bins=[0, 100, 500, 2000, float('inf')],
    labels=['Low Value', 'Regular', 'High Value', 'Premium']
)

print("\nCustomer Segmentation:")
print(customer_sales.head())

print("\nCustomer Segment Analysis:")
print(customer_sales.groupby('Customer_Segment', observed=True)['Total_Spending'].agg(['count', 'sum', 'mean']))

plt.figure(figsize=(10, 5))
sns.barplot(
    data=df.groupby('Country', as_index=False)['Revenue'].sum().nlargest(10, 'Revenue'),
    x='Country',
    y='Revenue',
    hue='Country',
    palette='viridis',
    legend=False
)
plt.title('Top 10 Countries by Revenue')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.lineplot(data=monthly_sales, x='Month', y='Revenue', hue='Year', marker='o')
plt.title('Monthly Revenue Trend')
plt.xlabel('Month')
plt.ylabel('Revenue')
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(
    data=customer_sales.groupby('Customer_Segment', observed=True)['Total_Spending'].sum().reset_index(),
    x='Customer_Segment',
    y='Total_Spending',
    hue='Customer_Segment',
    palette='Set2',
    legend=False
)
plt.title('Revenue by Customer Segment')
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.barplot(
    data=df.groupby('Description')['Revenue'].sum().nlargest(10).reset_index(),
    x='Revenue',
    y='Description',
    hue='Description',
    palette='magma',
    legend=False
)
plt.title('Top 10 Products by Revenue')
plt.tight_layout()
plt.show()

print("\nBUSINESS RECOMMENDATIONS")

print("1. Focus marketing on high-value and premium customers.")

print("2. Promote products with high sales and revenue.")

print("3. Identify peak sales months and plan special offers.")

print("4. Improve customer retention through loyalty programmes.")

print("5. Focus business expansion on high-revenue countries.")

print("\nPROJECT 03 COMPLETED SUCCESSFULLY!")
