from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression


def get_models(model_seed=45):

    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000)
    }