# 🏠 Immovlan Price Prediction — Machine Learning Pipeline

A complete end-to-end machine learning project focused on predicting Belgian real estate prices using Immovlan property listings.

This project extends the previous web scraping and data collection pipeline by transforming the collected real estate data into a production-style machine learning workflow with:

- Geographic preprocessing
- Feature engineering
- Multiple regression models
- Hyperparameter tuning
- Model evaluation
- Serialized ML pipelines

---

# 📌 Project Overview

The objective of this project is to predict property prices in Belgium using structured property listing data collected from Immovlan.

The project was designed as a continuation of the previous scraping pipeline where over 23,000+ Belgian property listings were collected and cleaned for machine learning purposes.

This repository focuses on:

- Data preprocessing
- Geolocation enrichment
- Distance-based geographic features
- Advanced feature engineering
- Machine learning training pipelines
- Model comparison
- Model persistence

---

# 🔗 Related Repository

## Previous Data Collection Project

This project is the continuation of the scraping and data collection pipeline:

👉 **Immovlan-Scraper**

```md
[https://github.com/JonbeshAhmadzai/Immovlan-Scraper]
```
👉 **Immovlan-Data-Analysis**

```md
[https://github.com/JonbeshAhmadzai/Immovlan-Data-Analysis]
```

The previous repository includes:

- Multi-page Immovlan scraping
- Province-based collection strategy
- Property information extraction
- Raw dataset generation
- Data cleaning pipeline
- Cleaned and preprocessed the dataset
- Performed exploratory data analysis (EDA)
- Created visualizations to understand patterns
- Analyzed price distribution and key influencing factors

---

# 🧠 Machine Learning Objectives

The project aims to:

- Predict real estate prices accurately
- Compare multiple regression models
- Engineer meaningful real-estate-specific features
- Incorporate geospatial intelligence
- Build reusable ML pipelines
- Prepare the project for future deployment/API integration

---

# 📂 Project Structure

```bash
Immovlan-Price-Prediction/
│
├── artifacts/
│   └── models/
│       ├── catboost_pipeline.pkl
│
├── data/
│   ├── raw/
│   │   └── immovlan_dataset_cleaned.csv
│   │
│   └── processed/
│       ├── zip_coordinates.csv
│       └── immovlan_dataset_with_coordinates.csv
│
├── models/
│   ├── catboost_model.py
│   ├── lightgbm_model.py
│   ├── random_forest_model.py
│   ├── xgboost_model.py
│   └── linearRegression.py
│
├── notebooks/
│   ├── preprocessing.ipynb
│   ├── ml_pipeline.ipynb
│   ├── linear_regression.ipynb
│   ├── polynomial_regression.ipynb
│   └── random_forest.ipynb
│
├── preprocessing/
│   ├── __init__.py
│   ├── preprocessing.py
│   └── feature_engineering.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# 📊 Dataset Information

The dataset contains Belgian property listings collected from Immovlan.

## Core Features

Examples of features used:

- Property price
- Living area
- Number of rooms
- Property type
- Garden availability
- Terrace area
- Surface of land
- Number of facades
- Building state
- Furnished status
- Swimming pool
- Geographic zip codes

---

# 🌍 Geographic Intelligence Layer

One of the major enhancements in this project is the integration of geographic information.

## Geographic Pipeline

The preprocessing pipeline:

1. Extracts unique Belgian zip codes
2. Uses geocoding to retrieve:
   - Latitude
   - Longitude
3. Computes distances to:
   - Brussels
   - Antwerp
   - Ghent
4. Enriches the dataset with geographic features

## Geographic Features Generated

- `latitude`
- `longitude`
- `dist_brussels`
- `dist_antwerp`
- `dist_ghent`

These features help the model better capture location-based pricing patterns.

---

# ⚙️ Feature Engineering

Additional engineered features were created to improve model learning.

## Engineered Features

### Property Efficiency

```python
area_per_room
```

Measures living area efficiency relative to number of rooms.

---

### Outdoor Space

```python
total_outdoor_area
```

Combines garden and terrace areas.

---

### Land Usage Ratio

```python
land_ratio
```

Relationship between living area and land surface.

---

### Outdoor Importance

```python
outdoor_ratio
```

Measures the importance of outdoor space relative to indoor living space.

---

### Building Density

```python
facade_density
```

Relationship between facades and number of rooms.

---

### Closest Major City Distance

```python
closest_city_distance
```

Distance to the nearest major Belgian city among Brussels, Antwerp, and Ghent.

---

# 🤖 Machine Learning Models

Multiple regression algorithms were implemented and compared.

## Models Used

### 1. Linear Regression

Baseline regression model used for initial benchmarking.

---

### 2. Random Forest Regressor

Ensemble tree-based model capable of capturing non-linear relationships.

---

### 3. XGBoost Regressor

Gradient boosting model optimized for structured tabular datasets.

---

### 4. LightGBM Regressor

Efficient gradient boosting framework optimized for speed and scalability.

---

### 5. CatBoost Regressor

Advanced gradient boosting algorithm with strong performance on categorical features.

Hyperparameter tuning was performed using:

```python
RandomizedSearchCV
```

---

# 🔧 Preprocessing Pipeline

The machine learning pipeline includes:

## Numerical Features

- Median imputation

## Categorical Features

- Most frequent imputation
- OneHotEncoding

## Pipeline Tools

Implemented using:

- `Pipeline`
- `ColumnTransformer`
- `SimpleImputer`
- `OneHotEncoder`

---

# 📈 Model Evaluation Metrics

The following metrics were used:

- R² Score
- RMSE
- MAE

Example evaluation:

```python
mean_absolute_error
mean_squared_error
r2_score
```

---
## Model Performance Comparison

| Model | Train R² | Test R² | MAE (€) | RMSE (€) | Notes |
|---|---|---|---|---|---|
| **CatBoost Regressor** | **0.933** | **0.786** | **74,252.74** | **125,617.68** | Best overall performance |
| XGBoost Regressor | 0.921 | 0.779 | 75,684.34 | 127,601.09 | Strong gradient boosting performance |
| LightGBM Regressor | 0.897 | 0.772 | 77,102.44 | 129,673.50 | Fast and efficient boosting model |
| Random Forest Regressor | 0.968 | 0.768 | 76,844.79 | 130,720.98 | Slight overfitting observed |
| Linear Regression | 0.601 | 0.612 | 110,908.95 | 169,263.03 | Baseline interpretable model |

---

## Best Performing Model

The final selected model was **CatBoost Regressor**, which achieved the best balance between predictive accuracy and generalization performance.

### Final CatBoost Results
- **Test R²:** 0.786
- **MAE:** €74,252
- **RMSE:** €125,618

CatBoost outperformed the other models while handling:
- mixed numerical and categorical features
- engineered geographic variables
- nonlinear feature interactions
- missing values efficiently

---

## Key Predictive Features

Across the ensemble models, the most influential features were:

- Living Area
- Closest City Distance
- Latitude / Longitude
- Surface of the Land
- Number of Rooms
- Building State
- Distance to Brussels
- Area per Room

These results suggest that both **property characteristics** and **geographic location features** play a major role in Belgian real estate pricing.

---

## Modeling Insights

### Linear Regression
Used as a baseline interpretable model.  
Provided useful coefficient analysis but struggled to capture nonlinear relationships.

### Tree-Based Models
Random Forest, XGBoost, LightGBM, and CatBoost significantly improved predictive performance by modeling:
- nonlinear interactions
- regional effects
- feature combinations
- complex pricing patterns

### Geographic Features
Adding:
- latitude
- longitude
- city distance metrics
- closest city distance

substantially improved model performance compared to using only raw property attributes.

# 💾 Model Persistence

Trained pipelines are serialized using:

```python
joblib
```

Saved models are stored inside:

```bash
artifacts/models/
```

This allows future:

- Model deployment
- API integration
- Streamlit dashboards
- Prediction services

---

# 🚀 Installation

## 1. Clone Repository

```bash
git clone [INSERT YOUR REPOSITORY LINK HERE]
cd Immovlan-Price-Prediction
```

---

## 2. Create Virtual Environment

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Pipeline

## Step 1 — Geographic Preprocessing

```bash
python preprocessing/preprocessing.py
```

This creates:

- `zip_coordinates.csv`
- `immovlan_dataset_with_coordinates.csv`

---

## Step 2 — Feature Engineering

```bash
python preprocessing/feature_engineering.py
```

---

## Step 3 — Train Models

### CatBoost

```bash
python models/catboost_model.py
```

### LightGBM

```bash
python models/lightgbm_model.py
```

### Random Forest

```bash
python models/random_forest_model.py
```

### XGBoost

```bash
python models/xgboost_model.py
```

### Linear Regression

```bash
python models/linearRegression.py
```

---

# 📓 Notebooks

The notebooks folder contains:

| Notebook | Purpose |
|---|---|
| `preprocessing.ipynb` | Data preprocessing exploration |
| `ml_pipeline.ipynb` | End-to-end ML workflow |
| `linear_regression.ipynb` | Baseline regression experimentation |
| `polynomial_regression.ipynb` | Non-linear regression experimentation |
| `random_forest.ipynb` | Tree-based model exploration |

---

# 🛠 Technologies Used

## Languages

- Python

## Libraries

- pandas
- numpy
- scikit-learn
- CatBoost
- XGBoost
- LightGBM
- geopy
- joblib

## Environment

- VS Code
- Jupyter Notebook
- Virtual Environments (venv)

---

# 📌 Future Improvements

Potential future extensions:

- Streamlit deployment
- FastAPI prediction API
- Docker containerization
- Advanced geospatial clustering
- Time-based price trend analysis
- Hyperparameter optimization automation
- Feature importance dashboards
- SHAP explainability integration

---

# 🎯 Key Learnings

Through this project, I gained hands-on experience in:

- Building modular ML pipelines
- Geographic feature engineering
- Real estate data preprocessing
- Hyperparameter tuning
- Structured project architecture
- Production-oriented model persistence
- Working with multiple gradient boosting frameworks
- End-to-end machine learning workflow design

---

# 👨‍💻 Author

**Jonbesh Ahmadzai**

Business Management & Marketing Graduate | AI & Data Science 

Areas of interest:

- Machine Learning
- Data Science
- Marketing Analytics
- Consumer Insights
- Predictive Modeling
- Business Intelligence

---

# ⭐ Repository Highlights

✅ End-to-end ML workflow  
✅ Geographic preprocessing pipeline  
✅ Advanced feature engineering  
✅ Multiple regression models  
✅ Hyperparameter tuning  
✅ Saved ML pipelines  
✅ Production-style project structure  
✅ Real-world Belgian housing data  

---

# 📜 License

This project is intended for educational and portfolio purposes.

