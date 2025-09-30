import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

# Load the California Housing dataset
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)

plt.figure(figsize=(10, 8), facecolor='white')

# Create scatter plot with proper syntax
scatter = plt.scatter(
    x=df['Longitude'],     # Correct column name with capital 'L'
    y=df['Latitude'],      # Correct column name
    c=df['Population'],    # Color by population
    cmap='coolwarm',       # Colormap
    alpha=0.7,             # Transparency
    s=10                  # Marker size
)

# Add colorbar
cbar = plt.colorbar(scatter)
cbar.set_label('Population')

plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Population Distribution in California')

plt.show()