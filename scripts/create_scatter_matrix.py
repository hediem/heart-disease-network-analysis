import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load heart disease dataset from CSV
file_path = 'heart_disease_data.csv'
df = pd.read_csv(file_path)

# Map numeric ChestPainType codes to readable labels
chest_pain_mapping = {
    0: 'Typical Angina',
    1: 'Atypical Angina',
    2: 'Non-anginal Pain',
    3: 'Asymptomatic',
}
df['ChestPainType'] = df['ChestPainType'].map(chest_pain_mapping)

# Custom color palette for chest pain categories
palette = {
    'Typical Angina': 'red',
    'Atypical Angina': 'orange',
    'Non-anginal Pain': 'green',
    'Asymptomatic': 'lightblue',
}

# Plot scatter matrix
sns.pairplot(
    df,
    hue='ChestPainType',
    vars=['Age', 'RestingBP', 'Cholesterol', 'MaxHR'],
    palette=palette,
)
plt.suptitle(
    'Scatter Matrix Plot of Age, RestingBP, Cholesterol, and MaxHR categorized by ChestPainType',
    y=1.02,
)
plt.show()
