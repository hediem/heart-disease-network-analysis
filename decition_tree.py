import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import time

def load_dataset(file_path, cache_path='cached_dataset_tree.pkl'):
    start_time = time.time()
    try:
        print("Loading cached dataset...")
        with open(cache_path, 'rb') as f:
            df = pickle.load(f)
        print("Cached dataset loaded successfully!")
    except FileNotFoundError:
        print("Cached dataset not found. Loading from file...")
        df = pd.read_csv(file_path)
        with open(cache_path, 'wb') as f:
            pickle.dump(df, f)
        print("Dataset loaded and cached successfully!")
    end_time = time.time()
    print(f"Time taken to load dataset: {end_time - start_time:.2f} seconds")
    return df

def train_decision_tree(df, features, target, test_size=0.2, random_state=42):
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    clf = DecisionTreeClassifier(random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Decision Tree Classifier Accuracy:", accuracy)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return clf, X_test, y_test, y_pred

def save_model(clf, model_path='decision_tree_model.pkl'):
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {model_path}")

def save_predictions(X_test, y_test, y_pred, output_path='predictions.csv'):
    results = X_test.copy()
    results['True_HeartDisease'] = y_test
    results['Predicted_HeartDisease'] = y_pred
    results.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")



def main():
    file_path = 'heart_disease_data.csv'
    features = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'ExerciseAngina',"closeness",	"betweenness",	"eigenvector",	"degree",	"modularity"]
    target = 'HeartDisease'

    df = load_dataset(file_path)
    
    clf, X_test, y_test, y_pred = train_decision_tree(df, features, target)
    
    # Save the trained model
    save_model(clf)
    
    # Save the test predictions
    save_predictions(X_test, y_test, y_pred)
    
    # Optionally, analyze feature importance
    feature_importance = pd.DataFrame({'Feature': features, 'Importance': clf.feature_importances_})
    print("Feature Importance:")
    print(feature_importance)

if __name__ == "__main__":
    main()
