from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def get_models(model_seed=45):

    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "DT": DecisionTreeClassifier(
                criterion="gini",
                random_state=model_seed
            ),
        "RF": RandomForestClassifier(
                n_estimators=100,
                max_features="sqrt",
                random_state=model_seed,
                 n_jobs=1
             ),
    }