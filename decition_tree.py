import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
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

def plot_roc_curve(y_test, y_pred_prob):
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob[:, 1])
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

def cross_validate_model(clf, X, y, cv=5):
    cv_scores = cross_val_score(clf, X, y, cv=cv, scoring='accuracy')
    print(f"Cross-Validation Scores: {cv_scores}")
    print(f"Mean Cross-Validation Score: {cv_scores.mean()}")

def main():
    file_path = 'heart_disease_centralities.csv'
    features = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'ExerciseAngina',"closeness",	"betweenness",	"eigenvector",	"degree",	"modularity"]  
    target = 'HeartDisease'

    df = load_dataset(file_path)
    
    clf, X_test, y_test, y_pred = train_decision_tree(df, features, target)
    
    # Save the trained model
    save_model(clf)
    
    # Save the test predictions
    save_predictions(X_test, y_test, y_pred)
    
    # Analyze feature importance
    feature_importance = pd.DataFrame({'Feature': features, 'Importance': clf.feature_importances_})
    print("Feature Importance:")
    print(feature_importance)
    
    # Plot ROC curve
    y_pred_prob = clf.predict_proba(X_test)
    plot_roc_curve(y_test, y_pred_prob)
    
    # Cross-validation
    X = df[features]
    y = df[target]
    cross_validate_model(clf, X, y)

if __name__ == "__main__":
    main()
