import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load your heart disease dataset
data = pd.read_csv('heart_disease_data.csv')

# Define feature columns and target column
feature_columns = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'ExerciseAngina']
target_column = 'HeartDisease'

# Preprocess the data
X = data[feature_columns]
y = data[target_column]

# Convert categorical features to numerical values if necessary
X = pd.get_dummies(X, columns=['ChestPainType', 'ExerciseAngina'])

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Standardize the features
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

# Initialize the models
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'k-NN': KNeighborsClassifier(),
    'Random Forest': RandomForestClassifier(random_state=42),
}

# Store results
results = []

# Train and evaluate each model
for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results.append({'Model': model_name, 'Accuracy': accuracy})
    print(f'{model_name} Accuracy: {accuracy:.2f}')

# Create a DataFrame with the results
results_df = pd.DataFrame(results)

# Export the results to an Excel file
results_df.to_excel('model_accuracy_results.xlsx', index=False)

print("Model accuracies have been saved to 'model_accuracy_results.xlsx'")
