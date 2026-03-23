"""
LightGBM training script for the Immovlan price prediction project.

This script:
- Loads engineered features from feature_engineering.py
- Splits the data into train and test sets
- Builds a preprocessing + LightGBM pipeline
- Tunes the model with RandomizedSearchCV
- Evaluates performance
- Prints feature importance
"""

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from feature_engineering import prepare_model_data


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


def build_lightgbm_pipeline(preprocessor):
    """Create a LightGBM pipeline."""
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                LGBMRegressor(
                    objective="regression",
                    random_state=42,
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=-1,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return model


def tune_lightgbm(model, X_train, y_train):
    """Tune LightGBM hyperparameters using RandomizedSearchCV."""
    param_grid = {
        "regressor__n_estimators": [300, 500, 700, 900],
        "regressor__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "regressor__num_leaves": [15, 31, 63, 127],
        "regressor__max_depth": [-1, 5, 10, 15, 20],
        "regressor__min_child_samples": [10, 20, 30, 50],
        "regressor__subsample": [0.7, 0.8, 0.9, 1.0],
        "regressor__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "regressor__reg_alpha": [0.0, 0.1, 0.5, 1.0],
        "regressor__reg_lambda": [0.0, 0.1, 0.5, 1.0],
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
    """Print top feature importances from the LightGBM model."""
    lgbm = model.named_steps["regressor"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": lgbm.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    print("\nTop 15 feature importances:")
    print(importance_df.head(15))


def main():
    """Run the full LightGBM training pipeline."""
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
    model = build_lightgbm_pipeline(preprocessor)

    model = tune_lightgbm(model, X_train, y_train)
    evaluate_model(model, X_train, X_test, y_train, y_test)
    print_feature_importance(model)


if __name__ == "__main__":
    main()