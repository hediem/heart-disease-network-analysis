import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# خواندن داده‌ها از فایل CSV
file_path = 'heart_disease_data.csv'  # مسیر فایل CSV شما
df = pd.read_csv(file_path)

# تبدیل مقادیر عددی ستون ChestPainType به مقادیر متنی برای فهم بهتر
chest_pain_mapping = {0: 'Typical Angina', 1: 'Atypical Angina', 2: 'Non-anginal Pain', 3: 'Asymptomatic'}
df['ChestPainType'] = df['ChestPainType'].map(chest_pain_mapping)

# تعریف رنگ‌های سفارشی برای انواع درد قفسه سینه
palette = {
    'Typical Angina': 'red',           # درد قفسه سینه مربوط به قلب
    'Atypical Angina': 'orange',       # درد قفسه سینه غیر مرتبط با قلب
    'Non-anginal Pain': 'green',       # درد تیز و غیر مستمر
    'Asymptomatic': 'lightblue'        # بدون علامت
}

# رسم ماتریس پراکندگی
sns.pairplot(df, hue='ChestPainType', vars=['Age', 'RestingBP', 'Cholesterol', 'MaxHR'], palette=palette)
plt.suptitle('Scatter Matrix Plot of Age, RestingBP, Cholesterol, and MaxHR categorized by ChestPainType', y=1.02)
plt.show()
