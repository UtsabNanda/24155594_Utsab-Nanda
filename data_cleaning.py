
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 1. LOAD DATASET
# ==============================

columns = [
    'sepal_length',
    'sepal_width',
    'petal_length',
    'petal_width',
    'species'
]

df = pd.read_csv('iris.data', header=None, names=columns)

print("First five records:")
print(df.head())

# ==============================
# 2. DATA INSPECTION
# ==============================

print("\nShape:", df.shape)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicates:", df.duplicated().sum())

# ==============================
# 3. DATA CLEANING
# ==============================

print("\nDuplicate records:")
print(df[df.duplicated()])

df.drop_duplicates(inplace=True)

print("\nShape after cleaning:", df.shape)
print("Duplicates remaining:", df.duplicated().sum())

# ==============================
# 4. EXPLORATORY DATA ANALYSIS
# ==============================

print("\nStarting EDA...")

# Species count
print("\nSpecies count:")
print(df['species'].value_counts())

# ------------------------------
# EDA 1: HISTOGRAMS
# ------------------------------

df.hist(figsize=(10, 8), bins=15)

plt.suptitle("Distribution of Iris Measurements")
plt.tight_layout()
plt.show()

# ------------------------------
# EDA 2: BOXPLOTS
# ------------------------------

plt.figure(figsize=(12, 8))

for i, column in enumerate(columns[:4], 1):
    plt.subplot(2, 2, i)
    sns.boxplot(data=df, x='species', y=column)
    plt.title(f'{column} by Species')
    plt.xticks(rotation=15)

plt.tight_layout()
plt.show()

# ------------------------------
# EDA 3: CORRELATION HEATMAP
# ------------------------------

correlation = df.select_dtypes(include='number').corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    linewidths=0.5
)

plt.title("Correlation Heatmap of Iris Measurements")
plt.show()
