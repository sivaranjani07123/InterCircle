
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

df = sns.load_dataset('titanic')

print(df.shape)
print(df.head())
df.info()
print(df.describe())

print(df.isna().sum())

df['age'] = df['age'].fillna(
    df.groupby(['pclass', 'sex'])['age'].transform('median')
)

df['embarked'] = df['embarked'].fillna(
    df['embarked'].mode()[0]
)

df = df.drop(columns=['deck'])

print(df.isna().sum())

print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates after cleaning:", df.duplicated().sum())

print(df.groupby('sex')['survived'].mean().round(2))

print(df.groupby('pclass')['survived'].agg(
    ['mean', 'count']
).round(2))

df['age_band'] = pd.cut(
    df['age'],
    [0, 12, 18, 40, 60, 100],
    labels=['Child', 'Teen', 'Adult', 'Middle-aged', 'Senior']
)

print(df.groupby('age_band', observed=True)['survived'].mean().round(2))

sns.barplot(data=df, x='sex', y='survived')
plt.title('Survival Rate by Gender')
plt.show()

sns.barplot(data=df, x='pclass', y='survived')
plt.title('Survival Rate by Passenger Class')
plt.show()

sns.barplot(data=df, x='age_band', y='survived')
plt.title('Survival Rate by Age Group')
plt.xticks(rotation=20)
plt.show()

print("Project Completed Successfully!")
