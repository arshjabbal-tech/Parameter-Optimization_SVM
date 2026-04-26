import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)

    print("Shape:", df.shape)   # optional (you can remove later)

    # DROP useless column (VERY IMPORTANT 🚨)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y


def generate_samples(X, y, n_samples=10):
    samples = []

    for i in range(n_samples):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=i
        )
        samples.append((X_train, X_test, y_train, y_test))

    return samples