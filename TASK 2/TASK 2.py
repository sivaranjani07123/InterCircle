
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset('iris')

print("Dataset loaded successfully!")

print("\nFirst five records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nCorrelation Matrix:")
print(df.select_dtypes(include='number').corr())

sns.set_theme(style="whitegrid", palette="Set2")

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='sepal_length', bins=20, kde=True, color='skyblue')
plt.title('Histogram of Sepal Length')
plt.xlabel('Sepal Length')
plt.ylabel('Frequency')
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x='species', y='sepal_length', palette='Set2', hue='species', legend=False)
plt.title('Average Sepal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Sepal Length')
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='sepal_length', y='petal_length', hue='species', palette='Set1', s=70)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length')
plt.ylabel('Petal Length')
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='species', y='petal_length', hue='species', palette='Pastel1', legend=False)
plt.title('Petal Length Distribution by Species')
plt.xlabel('Species')
plt.ylabel('Petal Length')
plt.show()

plt.figure(figsize=(8, 5))
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.show()

plt.figure(figsize=(8, 5))
sns.pairplot(df, hue='species', palette='husl')
plt.show()

print("\nProject 02 Completed Successfully!")
