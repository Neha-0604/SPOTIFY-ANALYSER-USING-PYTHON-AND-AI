# Step 1: Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Step 2: Load the dataset
df = pd.read_csv('spotify_dataset.csv')  # Replace with your actual file name
print("Dataset Loaded Successfully")
print(df.head())

# Step 3: Data Cleaning
df = df.drop_duplicates()
df = df.drop(['track_id', 'artist_name', 'track_name'], axis=1, errors='ignore')  # ignore if not present
print("\nMissing values:\n", df.isnull().sum())

# Optional: Drop rows with missing values
df = df.dropna()

# Step 4: Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()


correlations = df.corr()['popularity'].sort_values(ascending=False)
print("\nFeature correlation with Popularity:\n", correlations)

features = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
            'instrumentalness', 'liveness', 'valence', 'tempo']

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


kmeans = KMeans(n_clusters=4, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)


plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='energy', y='danceability', hue='cluster', palette='viridis')
plt.title('Energy vs Danceability by Cluster')
plt.xlabel('Energy')
plt.ylabel('Danceability')
plt.show()


cluster_means = df.groupby('cluster')[features + ['popularity']].mean().round(2)
print("\nCluster-wise Feature Averages:\n", cluster_means)
