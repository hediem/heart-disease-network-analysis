import pandas as pd
from sklearn.model_selection import train_test_split

# Load your dataset
df = pd.read_csv('heart_disease_data.csv')

# Check if the 'HeartDisease' column exists in the dataset
if 'HeartDisease' not in df.columns:
    raise ValueError("The dataset does not contain a 'HeartDisease' column.")

# Separate the data based on the 'HeartDisease' feature
heart_disease_data = df[df['HeartDisease'] == 1]
no_heart_disease_data = df[df['HeartDisease'] == 0]

# Split the heart disease data into 30/70 ratio
heart_disease_30, heart_disease_70 = train_test_split(heart_disease_data, test_size=0.7, random_state=42)

# Split the no heart disease data into 30/70 ratio
no_heart_disease_30, no_heart_disease_70 = train_test_split(no_heart_disease_data, test_size=0.7, random_state=42)

# Combine the 30% parts and the 70% parts
data_30 = pd.concat([heart_disease_30, no_heart_disease_30])
data_70 = pd.concat([heart_disease_70, no_heart_disease_70])

# Verify the split
print("30% Data Shape:", data_30.shape)
print("70% Data Shape:", data_70.shape)

# Save the split datasets to new CSV files (optional)
data_30.to_csv('data_30.csv', index=False)
data_70.to_csv('data_70.csv', index=False)
