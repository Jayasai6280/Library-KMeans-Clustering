
import pandas as pd
import pytest

from kmeans_clustering import (
    load_config,
    load_data,
    perform_clustering
)


@pytest.fixture
def sample_config():
    return {
        "min_clusters": 2,
        "max_clusters": 5,
        "random_state": 42,
        "cluster_column": "Cluster"
    }


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Age": [20, 22, 25, 45, 50, 48, 30, 32, 55, 60],
        "Monthly_Visits": [12, 15, 10, 3, 4, 2, 8, 9, 3, 2],
        "Books_Borrowed": [8, 10, 7, 2, 3, 1, 6, 5, 2, 1],
        "Monthly_Spending": [500, 650, 450, 150, 200, 100, 400, 420, 180, 120]
    })


def test_load_config():
    config = load_config()
    assert "features" in config
    assert "max_clusters" in config


def test_load_data():
    config = load_config()
    original, features = load_data(config)
    assert not original.empty
    assert not features.empty


def test_clustering_runs(sample_data, sample_config, tmp_path):
    results, best_k, score = perform_clustering(
        sample_data, sample_config, tmp_path
    )
    assert "Cluster" in results.columns
    assert 2 <= best_k <= 5
    assert -1 <= score <= 1


def test_empty_dataset(sample_config, tmp_path):
    empty_data = pd.DataFrame(
        columns=[
            "Age", "Monthly_Visits",
            "Books_Borrowed", "Monthly_Spending"
        ]
    )

    with pytest.raises(ValueError):
        perform_clustering(empty_data, sample_config, tmp_path)


def test_wrong_type_input(sample_config, tmp_path):
    with pytest.raises(TypeError):
        perform_clustering("invalid data", sample_config, tmp_path)


def test_missing_values(sample_data, sample_config, tmp_path):
    sample_data.loc[0, "Age"] = None

    with pytest.raises(ValueError):
        perform_clustering(sample_data, sample_config, tmp_path)


def test_negative_values(sample_data, sample_config, tmp_path):
    sample_data.loc[0, "Age"] = -10

    with pytest.raises(ValueError):
        perform_clustering(sample_data, sample_config, tmp_path)


def test_large_dataset(sample_data, sample_config, tmp_path):
    large_data = pd.concat(
        [sample_data] * 6000,
        ignore_index=True
    )

    assert len(large_data) == 60000

    with pytest.raises(ValueError, match="Dataset is too large"):
        perform_clustering(large_data, sample_config, tmp_path)


def test_invalid_cluster_range(sample_data, tmp_path):
    invalid_config = {
        "min_clusters": 5,
        "max_clusters": 2,
        "random_state": 42,
        "cluster_column": "Cluster"
    }

    with pytest.raises(ValueError):
        perform_clustering(sample_data, invalid_config, tmp_path)
