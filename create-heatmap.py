import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the dataset
file_path = 'heart_disease_data.csv'  # Update this with your actual file path
data = pd.read_csv(file_path)

# Display the first few rows of the data
print(data.head())

# Define numerical and categorical columns
numerical_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
categorical_cols = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 'ExerciseAngina', 'HeartDisease']

# Create transformers for numerical and categorical data
numerical_transformer = Pipeline(steps=[
    ('scaler', MinMaxScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first'))
])

# Combine transformers into a preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# Apply the transformations
data_preprocessed = preprocessor.fit_transform(data)

# Convert to DataFrame
encoded_cols = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_cols)
all_cols = numerical_cols + list(encoded_cols)
data_preprocessed = pd.DataFrame(data_preprocessed, columns=all_cols)

# Calculate the correlation matrix
correlation_matrix = data_preprocessed.corr()

# Save the correlation matrix to a text file
correlation_matrix.to_csv('correlation_matrix.txt', sep='\t')  # Use '\t' for tab-separated values

# Create the heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)

# Show the heatmap
plt.title('Correlation Heatmap of Heart Disease Dataset')
plt.show()
