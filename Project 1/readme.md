# California Housing Data Visualization



## Overview

In this exercise, you will analyze scikit-learn’s California Housing dataset, which is often used to test regressors. The goal is to explore the data through visualization and answer several analytical tasks.

## Tasks

1. **Plot Feature Distributions**

   - Plot the distribution of each feature. The continuous features should be plotted using Kernel Density Estimation (KDE).
   - Explain which method and parameters you used to set the kernel width.
   - Briefly discuss each feature distribution and note any interesting observations.

2. **Identify Bimodal Features**

   - Determine which of the quantitative features exhibit a bimodal distribution.
   - Provide a rationale for the observed peaks.

3. **Assess Representativeness of the Mean**

   - List all features for which the average (mean) is not representative of the overall distribution.
   - Explain for each of those features why the mean is presumably not representative.

4. **Predictive Features**

   - Name three features that you expect to be most predictive of the median house value.

## Data Source

- **Dataset:** California Housing dataset from scikit-learn

## Getting Started

1. **Install Dependencies**

   ```bash
   pip install scikit-learn pandas seaborn matplotlib
   ```

2. **Load the Dataset**

   ```python
   from sklearn.datasets import fetch_california_housing
   import pandas as pd

   data = fetch_california_housing(as_frame=True)
   df = pd.concat([data.data, data.target.rename('MedHouseVal')], axis=1)
   ```

3. **Visualize and Analyze**

   - Generate KDE plots for each feature.
   - Annotate bimodal distributions.
   - Compute mean vs. distribution skewness.
   - Correlate features with median house value.


