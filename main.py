import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
df["Car_Age"] = 2025 - df['year']
df.drop(['year','name'], axis=1, inplace=True)

# Safe outlier removal
print("Rows before outlier removal:", df.shape[0])
df = df[df['selling_price'] < df['selling_price'].quantile(0.99)]
df = df[df['km_driven'] < df['km_driven'].quantile(0.99)]
print("Rows after outlier removal:", df.shape[0])

fuel_le = LabelEncoder().fit(df['fuel'])
seller_le = LabelEncoder().fit(df['seller_type'])
trans_le = LabelEncoder().fit(df['transmission'])
owner_le = LabelEncoder().fit(df['owner'])

df['fuel'] = fuel_le.transform(df['fuel'])
df['seller_type'] = seller_le.transform(df['seller_type'])
df['transmission'] = trans_le.transform(df['transmission'])
df['owner'] = owner_le.transform(df['owner'])

X = df[['Car_Age','km_driven','fuel','seller_type','transmission','owner']].values
y = df['selling_price'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=300, random_state=42, max_depth=10)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

importances = model.feature_importances_
features = ['Car_Age','km_driven','fuel','seller_type','transmission','owner']
plt.figure(figsize=(8,5))
plt.barh(features, importances, color='skyblue')
plt.title("Feature Importance")
plt.show()

def prediction():
    print("Enter car details to predict selling price:")
    car_age = float(input("Car Age (years): "))
    km_driven = float(input("Km Driven: "))
    fuel = input("Fuel Type (Petrol/Diesel/CNG): ")
    seller_type = input("Seller Type (Dealer/Individual): ")
    transmission = input("Transmission (Manual/Automatic): ")
    owner = input("Owner (First Owner/Second Owner/Third Owner): ")
    
    fuel_encoded = fuel_le.transform([fuel])[0]
    seller_encoded = seller_le.transform([seller_type])[0]
    trans_encoded = trans_le.transform([transmission])[0]
    owner_encoded = owner_le.transform([owner])[0]
    
    new_car = np.array([[car_age, km_driven, fuel_encoded, seller_encoded, trans_encoded, owner_encoded]])
    predicted_price = model.predict(new_car)
    print(f"Predicted Car Selling Price: ₹{predicted_price[0]:.2f} Lakhs")

prediction()
