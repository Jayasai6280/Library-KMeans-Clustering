
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent

logging.basicConfig(
    filename=BASE_DIR / "clustering_errors.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_config():
    config_path = BASE_DIR / "config.json"

    if not config_path.exists():
        raise FileNotFoundError("config.json was not found.")

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    required = [
        "data_file", "output_directory", "features",
        "min_clusters", "max_clusters", "random_state",
        "cluster_column"
    ]

    for key in required:
        if key not in config:
            raise ValueError(f"Missing configuration: {key}")

    if not isinstance(config["features"], list) or not config["features"]:
        raise ValueError("Features must be a non-empty list.")

    if config["min_clusters"] < 2:
        raise ValueError("Minimum clusters must be at least 2.")

    if config["max_clusters"] <= config["min_clusters"]:
        raise ValueError("Maximum clusters must exceed minimum clusters.")

    return config


def load_data(config):
    data_path = BASE_DIR / config["data_file"]

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing = [
        col for col in config["features"]
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df[config["features"]].copy()

    for column in config["features"]:
        data[column] = pd.to_numeric(data[column], errors="raise")

    if data.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not (data >= 0).all().all():
        raise ValueError("Feature values cannot be negative.")

    return df, data


def perform_clustering(data, config, output_dir):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if data.empty:
        raise ValueError("Cannot cluster an empty dataset.")

    if len(data) > 50000:
        raise ValueError(
            "Dataset is too large. Maximum allowed rows: 50000."
        )

    if len(data) < config["min_clusters"] + 1:
        raise ValueError("Not enough records for clustering.")

    if data.isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(data[col])
        for col in data.columns
    ):
        raise TypeError("All features must be numeric.")

    if not (data >= 0).all().all():
        raise ValueError("Feature values cannot be negative.")

    if not all(data.nunique() > 1):
        raise ValueError("Each feature must contain multiple unique values.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    minimum = config["min_clusters"]
    maximum = min(config["max_clusters"], len(data) - 1)

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    cluster_counts = []
    silhouette_scores = []

    for k in range(minimum, maximum + 1):
        model = KMeans(
            n_clusters=k,
            random_state=config["random_state"],
            n_init=10
        )

        labels = model.fit_predict(scaled_data)

        if len(set(labels)) > 1:
            score = silhouette_score(scaled_data, labels)
            cluster_counts.append(k)
            silhouette_scores.append(score)

    if not silhouette_scores:
        raise ValueError("Unable to calculate silhouette scores.")

    best_index = silhouette_scores.index(max(silhouette_scores))
    best_k = cluster_counts[best_index]
    best_score = silhouette_scores[best_index]

    final_model = KMeans(
        n_clusters=best_k,
        random_state=config["random_state"],
        n_init=10
    )

    labels = final_model.fit_predict(scaled_data)

    results = data.copy()
    results[config["cluster_column"]] = labels

    plt.figure(figsize=(8, 5))
    plt.plot(cluster_counts, silhouette_scores, marker="o")
    plt.title("Silhouette Score for Different K Values")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(cluster_counts)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "silhouette_plot.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(
        scaled_data[:, 0],
        scaled_data[:, 1],
        c=labels,
        cmap="viridis"
    )
    plt.title("Library Customer Clusters")
    plt.xlabel(data.columns[0])
    plt.ylabel(data.columns[1])
    plt.tight_layout()
    plt.savefig(output_dir / "customer_clusters.png")
    plt.close()

    return results, best_k, best_score


def run_project():
    try:
        config = load_config()
        output_dir = BASE_DIR / config["output_directory"]

        original_df, features = load_data(config)

        results, best_k, best_score = perform_clustering(
            features, config, output_dir
        )

        original_df[config["cluster_column"]] = results[
            config["cluster_column"]
        ]

        output_file = output_dir / "clustered_library_customers.csv"
        original_df.to_csv(output_file, index=False)

        print("Library customer dataset loaded successfully.")
        print("\nOptimal number of clusters:", best_k)
        print("Best silhouette score:", round(best_score, 4))
        print("\nCustomer cluster counts:")
        print(results[config["cluster_column"]].value_counts().sort_index())
        print("\nProcessed dataset saved:", output_file)
        print("Silhouette plot and customer cluster plot saved.")
        print("\nK-Means clustering completed successfully!")

    except Exception as error:
        logging.exception("Clustering project failed")
        print("Error:", error)


if __name__ == "__main__":
    run_project()
