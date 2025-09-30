from sklearn.datasets import fetch_california_housing
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import GridSearchCV
from scipy.stats import zscore
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the California housing data
california = fetch_california_housing(as_frame=True)
df = california.frame

# Extract each feature into its own array
median_income   = df['MedInc'].to_numpy()
house_age       = df['HouseAge'].to_numpy()
average_rooms   = df['AveRooms'].to_numpy()
average_bedrooms= df['AveBedrms'].to_numpy()
population      = df['Population'].to_numpy()
average_occup   = df['AveOccup'].to_numpy()
latitude        = df['Latitude'].to_numpy()
longitude       = df['Longitude'].to_numpy()

# 2. Outlier handling via Z‑score
def handle_outliers_zscore(data, threshold=3):
    zs = zscore(data)
    mask = np.abs(zs) > threshold
    median_val = np.median(data)
    return np.where(mask, median_val, data)

median_income_clean    = handle_outliers_zscore(median_income)
house_age_clean        = handle_outliers_zscore(house_age)
average_rooms_clean    = handle_outliers_zscore(average_rooms)
average_bedrooms_clean = handle_outliers_zscore(average_bedrooms)
population_clean       = handle_outliers_zscore(population)
average_occup_clean    = handle_outliers_zscore(average_occup)
latitude_clean         = handle_outliers_zscore(latitude)
longitude_clean        = handle_outliers_zscore(longitude)

# 3. Silverman’s rule‑of‑thumb for Gaussian KDE bandwidth
def silverman_bandwidth(data):
    sigma = np.std(data, ddof=1)
    iqr = np.percentile(data, 75) - np.percentile(data, 25)
    n = len(data)
    # Silverman’s factor
    bw = 0.9 * min(sigma, iqr / 1.34) * n ** (-1/5)
    return bw

# 4. Cross‑validated bandwidth selection over a grid
def select_best_bandwidth(data, bw_range=(0.1, 0.4), num=20, cv_folds=5):
    grid = {'bandwidth': np.linspace(bw_range[0], bw_range[1], num)}
    kde = KernelDensity(kernel='gaussian')
    search = GridSearchCV(kde, param_grid=grid, cv=cv_folds)
    search.fit(data[:, None])
    return search.best_params_['bandwidth']

bandwidths = {
    'median_income':    select_best_bandwidth(median_income_clean),
    'house_age':        select_best_bandwidth(house_age_clean),
    'average_rooms':    select_best_bandwidth(average_rooms_clean),
    'avg_bedrooms':     select_best_bandwidth(average_bedrooms_clean),
    'population':       select_best_bandwidth(population_clean),
    'avg_occupancy':    select_best_bandwidth(average_occup_clean),
    'latitude':         select_best_bandwidth(latitude_clean),
    'longitude':        select_best_bandwidth(longitude_clean),
}

print("Silverman bandwidths for each feature:")
for feat, bw in bandwidths.items():
    print(f"  {feat}: {bw:.4f}")

# 5. Plot KDEs using seaborn
fig, axes = plt.subplots(8, 1, figsize=(12, 60), constrained_layout=True)

features = [
    (median_income_clean,    'Median Income',   bandwidths['median_income'],   'blue'),
    (house_age_clean,        'House Age',       bandwidths['house_age'],       'green'),
    (average_rooms_clean,    'Average Rooms',   bandwidths['average_rooms'],   'red'),
    (average_bedrooms_clean, 'Average Bedrooms',bandwidths['avg_bedrooms'],    'purple'),
    (population_clean,       'Population',      bandwidths['population'],       'orange'),
    (average_occup_clean,    'Average Occupancy',bandwidths['avg_occupancy'],  'brown'),
    (latitude_clean,         'Latitude',        bandwidths['latitude'],         'pink'),
    (longitude_clean,        'Longitude',       bandwidths['longitude'],        'gray'),
]

for ax, (data, title, bw, color) in zip(axes, features):
    sns.kdeplot(data, shade=True, bw=bw, color=color, ax=ax)
    ax.set_title(f'KDE of {title}')
    ax.set_xlabel(title)
    ax.set_ylabel('Density')

plt.show()
