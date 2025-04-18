import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the dataset
file_path = 'heart_disease_data.csv'  # Update with your actual file path
df = pd.read_csv(file_path)

# Drop unnecessary columns (e.g., 'ID') if applicable
if 'ID' in df.columns:
    df = df.drop(columns=['ID'])

# Treat all features as numerical
# Step 1: Calculate the correlation matrix
correlation_matrix = df.corr()

# Step 2: Set the correlation threshold
threshold = 0.9

# Step 3: Identify highly correlated features
upper_triangle = correlation_matrix.where(
    (correlation_matrix > threshold) & (correlation_matrix < 1)
)

# Step 4: Determine features to drop based on correlation
features_to_drop = set()
for column in correlation_matrix.columns:
    correlated_columns = correlation_matrix.index[correlation_matrix[column] > threshold].tolist()
    if column in correlated_columns:
        correlated_columns.remove(column)  # Remove self-correlation
    features_to_drop.update(correlated_columns)

# Drop highly correlated features
df_selected = df.drop(columns=list(features_to_drop))

# Display the selected features and dropped features
print(f"Features dropped due to high correlation: {features_to_drop}")
print(f"Remaining features after selection: {df_selected.columns.tolist()}")

# Step 5: Split the dataset into features (X) and target (y)
X = df_selected.drop('HeartDisease', axis=1)  # 'HeartDisease' is the target
y = df_selected['HeartDisease']

# Step 6: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Step 7: Normalize the data
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
random_state = 42
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=random_state),
    'k-NN': KNeighborsClassifier(),
    'Random Forest': RandomForestClassifier(random_state=random_state),
    'SVM (Linear Kernel)': SVC(kernel='linear', random_state=random_state),
    'SVM (RBF Kernel)': SVC(kernel='rbf', random_state=random_state),
    'SVM (Polynomial Kernel)': SVC(kernel='poly', random_state=random_state),
    'SVM (Sigmoid Kernel)': SVC(kernel='sigmoid', random_state=random_state)
}

# Dictionary to store metrics
metrics = {}

# Train and evaluate each model
for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    class_report = classification_report(y_test, y_pred, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # Store metrics
    metrics[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Classification Report': class_report,
        'Confusion Matrix': conf_matrix.tolist()  # Convert matrix to list for export
    }

    # Print metrics for this model
    print(f"{model_name} Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Classification Report:\n", class_report)
    print("Confusion Matrix:\n", conf_matrix)

# --- Correlation Matrix Visualization ---
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".4f", cmap='coolwarm', cbar=True)
plt.title('Correlation Matrix')
plt.savefig('correlation_matrix.png')  # Save the heatmap as an image

# Export results to Excel
excel_file = 'model_results.xlsx'
with pd.ExcelWriter(excel_file, engine='xlsxwriter') as writer:
    # Export correlation matrix
    pd.DataFrame(correlation_matrix).to_excel(writer, sheet_name='Correlation Matrix')
    
    # Export selected features
    pd.DataFrame({
        'Selected Features': df_selected.columns,
        'Dropped Features': list(features_to_drop) + [None] * (len(df_selected.columns) - len(features_to_drop))
    }).to_excel(writer, sheet_name='Feature Selection', index=False)
    
    # Export metrics for each model
    metrics_df = pd.DataFrame(metrics).T  # Transpose to make models rows
    metrics_df.to_excel(writer, sheet_name='Model Metrics')
    
    # Export confusion matrices for each model
    for model_name, values in metrics.items():
        # Shorten the sheet name to comply with Excel's 31-character limit
        sheet_name = (model_name[:20] + ' Conf Matrix')[:31]
        conf_matrix_df = pd.DataFrame(values['Confusion Matrix'])
        conf_matrix_df.to_excel(writer, sheet_name=sheet_name, index=False)

print(f"Results exported to {excel_file}")
