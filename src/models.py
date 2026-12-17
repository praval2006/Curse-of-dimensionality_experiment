from sklearn.neighbors import KNeighborsClassifier


def get_models(model_seed=45):

    return {
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }