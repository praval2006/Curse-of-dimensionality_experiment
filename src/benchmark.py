from data_generator import generate_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from models import get_models
from sklearn.metrics import accuracy_score
from time import perf_counter
from sklearn.metrics.pairwise import euclidean_distances
import pandas as pd
import os

trials = 5

# Store experimental measurements
results = []
distance_results = []

for trial in range(trials):

    # Random seeds
    data_seed = 42 + 4 * trial
    noise_seed = data_seed + 1
    split_seed = data_seed + 2
    model_seed = data_seed + 3

    X_full, y = generate_dataset(data_seed, noise_seed)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_full,
        y,
        test_size=0.2,
        random_state=split_seed,
        stratify=y
    )

    # Dimensionality selection
    dimensions = [5, 10, 20, 50, 100, 200, 500, 1000]

    for d in dimensions:

        X_train_d = X_train[:, :d]
        X_test_d = X_test[:, :d]

        # Feature standardisation
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train_d)
        X_test_scaled = scaler.transform(X_test_d)

        # Initialise models
        models = get_models(model_seed)

        for name, model in models.items():

            # Measure fitting time
            start = perf_counter()
            model.fit(X_train_scaled, y_train)
            fit_ms = (perf_counter() - start) * 1000

            # Measure prediction time
            start = perf_counter()
            y_pred = model.predict(X_test_scaled)
            predict_ms = (perf_counter() - start) * 1000

            # Evaluate accuracy
            accuracy = accuracy_score(y_test, y_pred)

            # Store model measurements
            results.append({
                "trial": trial + 1,
                "features": d,
                "model": name,
                "accuracy": accuracy,
                "fit_ms": fit_ms,
                "predict_ms": predict_ms
            })

            print(
                f"Trial: {trial + 1} | "
                f"Features: {d} | "
                f"{name} | Accuracy: {accuracy:.2%} | "
                f"Fit: {fit_ms:.2f} ms | "
                f"Predict: {predict_ms:.2f} ms"
            )

        # Calculate Euclidean distances
        distances = euclidean_distances(
            X_test_scaled, X_train_scaled
        )

        # Find nearest and farthest observations
        nearest = distances.min(axis=1)
        farthest = distances.max(axis=1)

        # Prevent division by zero
        valid = nearest > 0

        # Calculate relative distance contrast
        contrast = (
            farthest[valid] - nearest[valid]
        ) / nearest[valid]

        mean_contrast = (
            contrast.mean() if valid.any() else float("nan")
        )

        # Store distance measurements
        distance_results.append({
            "trial": trial + 1,
            "features": d,
            "relative_contrast": mean_contrast
        })

        print(
            f"Trial: {trial + 1} | "
            f"Features: {d} | "
            f"Relative contrast: {mean_contrast:.4f}"
        )

# Create results directory
os.makedirs("results", exist_ok=True)

# Save model measurements
pd.DataFrame(results).to_csv(
    "results/metrics.csv",
    index=False
)

# Save distance measurements
pd.DataFrame(distance_results).to_csv(
    "results/distance_concentration.csv",
    index=False
)

print("Results saved successfully.")
print(f"Model evaluations: {len(results)}")
print(f"Distance measurements: {len(distance_results)}")
            