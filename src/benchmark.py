from data_generator import generate_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from models import get_models
from sklearn.metrics import accuracy_score


X_full, y = generate_dataset()

#Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_full,
    y,
    test_size=0.2,
    random_state=44,
    stratify=y
)

#Dimensionality selection
d = 5

X_train_d = X_train[:, :d]
X_test_d = X_test[:, :d]

#Feature standardisation
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_d)
X_test_scaled = scaler.transform(X_test_d)

print(X_train_scaled.shape)
print(X_test_scaled.shape)

#Implementing the model
models = get_models()

for name, model in models.items():

    # Train model
    model.fit(X_train_scaled, y_train)

    # Generate prediction
    y_pred = model.predict(X_test_scaled)

    # Evaluate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print(f"{name} Accuracy: {accuracy:.2%}")