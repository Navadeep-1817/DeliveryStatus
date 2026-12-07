import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from prefect_pipeline import DATASET_PATH, preprocess_data, train_models


@pytest.fixture(scope="module")
def source_data():
    return pd.read_csv(DATASET_PATH)


@pytest.fixture(scope="module")
def preprocessed_data(source_data):
    return preprocess_data.fn(source_data)


@pytest.fixture(scope="module")
def trained_models(preprocessed_data):
    X_train, _, y_train, _, preprocessor = preprocessed_data
    return train_models.fn(X_train, y_train, preprocessor)


def test_preprocessing_splits_expected_features_and_labels(preprocessed_data):
    X_train, X_test, y_train, y_test, _ = preprocessed_data
    expected_features = {
        "delivery_distance_km",
        "items_in_order",
        "warehouse_region",
        "weather_condition",
        "shipping_priority",
        "dispatch_hour",
    }

    assert set(X_train.columns) == expected_features
    assert set(X_test.columns) == expected_features
    assert len(X_train) + len(X_test) == 650
    assert set(y_train.unique()) == {"on_time", "delayed"}
    assert set(y_test.unique()) == {"on_time", "delayed"}


def test_training_returns_both_expected_models(trained_models, preprocessed_data):
    _, X_test, y_train, _, _ = preprocessed_data

    assert set(trained_models) == {"Logistic Regression", "Random Forest"}
    for model in trained_models.values():
        assert set(model.predict(X_test)).issubset(set(y_train.unique()))


def test_model_performance_meets_minimum_thresholds(
    trained_models, preprocessed_data
):
    _, X_test, _, y_test, _ = preprocessed_data

    for name, model in trained_models.items():
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        delayed_f1 = f1_score(
            y_test,
            predictions,
            pos_label="delayed",
            zero_division=0,
        )

        assert accuracy >= 0.75, f"{name} accuracy fell below 0.75: {accuracy:.3f}"
        assert delayed_f1 >= 0.60, f"{name} F1 fell below 0.60: {delayed_f1:.3f}"
