from sklearn.preprocessing import MinMaxScaler

def normalize_data(df, features):
    print("Normalizing data...")
    scaler = MinMaxScaler()
    data = scaler.fit_transform(df[features])
    print("Data normalization complete!")
    return data
