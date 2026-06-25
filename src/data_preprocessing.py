import pandas as pd
from sklearn.model_selection import train_test_split

def load_train_data(train_path, rul_cap=125):
    # load the NASA training dataset
    train_df = pd.read_csv(train_path, sep=r"\s+", header=None)

    # assign column names
    column_names = (
        ["id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    train_df.columns = column_names

    # CREATE max_cycle and RUL (Remaining Useful Life) features
    train_df["max_cycle"] = train_df.groupby("id")["cycle"].transform("max")

    train_df["RUL"] = train_df["max_cycle"] - train_df["cycle"]

    # Clip the maximum RUL to help the model focus on engine degradation
    train_df["RUL"] = train_df["RUL"].clip(upper=rul_cap)

    return train_df


def load_test_data(test_path):
    # load the NASA test dataset
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None)

    # assign column names
    column_names = (
        ["id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    test_df.columns = column_names

    # only keep the last cycle of every engine
    final_test_df = test_df.groupby("id").last().reset_index()

    return test_df, final_test_df


def load_actual_rul(rul_path):
    # load the true RUL values for the NASA test set
    actual_rul = pd.read_csv(rul_path, sep=r"\s+", header=None)

    actual_rul.columns = ["Actual_RUL"]

    return actual_rul


def get_feature_cols():
    # features used for model training
    feature_cols = (
        ["cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    return feature_cols

def get_train_validation_split(train_df, feature_cols):
    # split features and target variable
    X = train_df[feature_cols]
    y = train_df["RUL"]

    # split into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_val, y_train, y_val