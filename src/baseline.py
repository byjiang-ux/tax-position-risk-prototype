
from sklearn.linear_model import LogisticRegression


def train_baseline(X_train_scaled, y_train):
    model = LogisticRegression(max_iter=500)
    model.fit(X_train_scaled, y_train)
    return model
