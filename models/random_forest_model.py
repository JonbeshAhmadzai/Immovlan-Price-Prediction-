"""
Model training script for the Immovlan price prediction project.

This script:
- Loads engineered features from feature_engineering.py
- Splits the data into train and test sets
- Builds a preprocessing + Random Forest pipeline
- Trains the model
- Evaluates performance
- Prints feature importance
"""

import pandas as pd
from pathlib import Path
import sys
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from preprocessing.feature_engineering import prepare_model_data

ARTIFACTS_DIR = BASE_DIR /"artifacts"/"models"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT_PATH = ARTIFACTS_DIR / "random_forest_pipeline.pkl"

def build_preprocessor(numeric_cols, categorical_cols):
    """Build preprocessing pipelines for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


def build_random_forest_pipeline(preprocessor):
    """Create a Random Forest pipeline."""
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return model


def tune_random_forest(model, X_train, y_train):
    """Tune Random Forest hyperparameters using RandomizedSearchCV."""
    param_grid = {
        "regressor__n_estimators": [300, 500, 700, 900],
        "regressor__max_depth": [10, 20, 30, None],
        "regressor__min_samples_split": [2, 5, 10],
        "regressor__min_samples_leaf": [1, 2, 4],
        "regressor__max_features": ["sqrt", "log2"],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=20,
        cv=3,
        scoring="r2",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )

    search.fit(X_train, y_train)

    print("\nBest parameters:")
    print(search.best_params_)

    return search.best_estimator_


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Evaluate the trained model on train and test data."""
    y_pred = model.predict(X_test)

    train_r2 = model.score(X_train, y_train)
    test_r2 = model.score(X_test, y_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\nModel performance:")
    print("Train R2:", round(train_r2, 3))
    print("Test R2:", round(test_r2, 3))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 3))

    return y_pred


def print_feature_importance(model):
    """Print top feature importances from the Random Forest model."""
    rf = model.named_steps["regressor"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": rf.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    print("\nTop 15 feature importances:")
    print(importance_df.head(15))


def main():
    """Run the full Random Forest training pipeline."""
    X, y, numeric_cols, categorical_cols = prepare_model_data()

    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print("Numeric columns:", len(numeric_cols))
    print("Categorical columns:", len(categorical_cols))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    model = build_random_forest_pipeline(preprocessor)

    model = tune_random_forest(model, X_train, y_train)
    evaluate_model(model, X_train, X_test, y_train, y_test)
    print_feature_importance(model)


if __name__ == "__main__":
    main()
