# train.py
from models import train_random_forest, train_decision_tree, train_naive_bayes, evaluate_model, save_model
from utils import load_data, create_folder
from sklearn.model_selection import train_test_split

# -----------------------------
# SETTINGS
# -----------------------------
DATA_PATH = "C:/Users/Arushi/OneDrive/Desktop/Medicine_access/data/processed data/ihme_feat_engg.csv" # Path to preprocessed CSV
TARGET_COLUMN = "availability_group"                   # Name of target column
MODEL_SAVE_PATH = "models/saved/"

# -----------------------------
# Prepare data
# -----------------------------
X, y = load_data(DATA_PATH, TARGET_COLUMN)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Make sure model folder exists
create_folder(MODEL_SAVE_PATH)

# -----------------------------
# Train models
# -----------------------------
rf_model = train_random_forest(X_train, y_train)
dt_model = train_decision_tree(X_train, y_train)
nb_model = train_naive_bayes(X_train, y_train)

# -----------------------------
# Evaluate models
# -----------------------------
for model, name in zip([rf_model, dt_model, nb_model], ['Random Forest', 'Decision Tree', 'Naive Bayes']):
    print(f"\n{name} Results:")
    evaluate_model(model, X_test, y_test)

# -----------------------------
# Save models
# -----------------------------
save_model(rf_model, MODEL_SAVE_PATH + "rf_model.pkl")
save_model(dt_model, MODEL_SAVE_PATH + "dt_model.pkl")
save_model(nb_model, MODEL_SAVE_PATH + "nb_model.pkl")
