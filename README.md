
# Library Management System – K-Means Clustering

## Project Description
This project uses the K-Means clustering algorithm to segment library customers based on their age, monthly visits, books borrowed, and monthly spending.

## Objectives
- Group similar library customers into clusters.
- Find the optimal number of clusters using silhouette scores.
- Visualize customer groups.
- Save clustering results to a CSV file.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Pytest

## Features
- Data loading and input validation.
- StandardScaler for feature scaling.
- K-Means clustering.
- Silhouette score analysis.
- Automatic selection of the best cluster count.
- Error logging.
- Automated tests.

## Configuration
Project settings are stored in config.json, including the dataset name, feature columns, cluster range, and random state.

## Output
The outputs folder contains:
- clustered_library_customers.csv
- silhouette_plot.png
- customer_clusters.png

## Testing
Run the automated tests using:

```bash
python -m pytest -v
```

## Run the Project
Run the clustering program using:

```bash
python kmeans_clustering.py
```

## Design Decisions
- StandardScaler is used because the dataset features have different scales.
- Silhouette scores help identify a suitable number of clusters.
- Random state is configured to make results reproducible.
- Configuration settings are kept outside the main Python program.
