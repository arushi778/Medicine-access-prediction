# models.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# -----------------------------
# Model Training Functions
# -----------------------------
def train_random_forest(X_train, y_train, **kwargs):
    rf = RandomForestClassifier(random_state=42, **kwargs)
    rf.fit(X_train, y_train)
    return rf

def train_decision_tree(X_train, y_train, **kwargs):
    dt = DecisionTreeClassifier(random_state=42, **kwargs)
    dt.fit(X_train, y_train)
    return dt

def train_naive_bayes(X_train, y_train):
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    return nb

# -----------------------------
# Evaluation Function
# -----------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return acc

# -----------------------------
# Save Model
# -----------------------------
def save_model(model, filename):
    joblib.dump(model, filename)
    print(f"Model saved as {filename}")
