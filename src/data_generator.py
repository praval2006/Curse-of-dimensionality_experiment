import numpy as np
from sklearn.datasets import make_classification


#generating the dataset for the experiment
def generate_dataset(data_seed=42, noise_seed=43):

    X, y = make_classification(
        n_samples=2000,
        n_features=5,
        n_informative=5,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        flip_y=0.0,
        class_sep=1.0,
        random_state=data_seed
    )

    return X, y


if __name__ == "__main__":

    X, y = generate_dataset()

    print("Feature matrix:", X.shape)
    print("Labels:", y.shape)