import pandas as pd
import numpy as np
import pickle

# Loading Dataset
DATA_PATH = "GroundWater2021.csv"

df = pd.read_csv(DATA_PATH)

#Feature Selection
FEATURE_COLS = [
    "pH Min", "pH Max",
    "Conductivity (µmhos/cm) Min",
    "Conductivity (µmhos/cm) Max",
    "Temperature Min", "Temperature Max"
]

CATEGORICAL_COL = "STATE"

df_model = df[FEATURE_COLS + [CATEGORICAL_COL]].copy()

df_model["contamination_risk"] = (
    (df["Conductivity (µmhos/cm) Max"] > 3000) |
    (df["pH Max"] > 8.5) |
    (df["pH Min"] < 6.5)
).astype(int)

#Handling missin values
def median_impute(df, columns):
    for col in columns:
        median = df[col].median()
        df[col] = df[col].fillna(median)
    return df

df_model = median_impute(df_model, FEATURE_COLS)

#Categorical Encoding
def one_hot_encode(df, column):
    categories = df[column].unique()
    for cat in categories:
        df[f"{column}_{cat}"] = (df[column] == cat).astype(int)
    df.drop(column, axis=1, inplace=True)
    return df

df_model = one_hot_encode(df_model, CATEGORICAL_COL)

# Train-Test Split
def train_test_split(X, y, test_size=0.2, seed=42):
    np.random.seed(seed)
    indices = np.random.permutation(len(X))
    test_len = int(len(X) * test_size)

    test_idx = indices[:test_len]
    train_idx = indices[test_len:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

X = df_model.drop("contamination_risk", axis=1).values
y = df_model["contamination_risk"].values

X_train, X_test, y_train, y_test = train_test_split(X, y)

#Feature Scaling (Z-score)
def standardize(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, mean, std

X_train, X_test, mean, std = standardize(X_train, X_test)

#Preprocessing data saving
data_bundle = {
    "X_train": X_train,
    "X_test": X_test,
    "y_train": y_train,
    "y_test": y_test,
    "scaler": {
        "mean": mean,
        "std": std
    }
}

with open("groundwater_2021_preprocessed.pkl", "wb") as f:
    pickle.dump(data_bundle, f)

print("Preprocessing completed successfully.")
print("Saved file: groundwater_2021_preprocessed.pkl")
