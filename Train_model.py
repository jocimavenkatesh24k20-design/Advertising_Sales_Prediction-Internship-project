import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load the dataset
df = pd.read_csv("advertising.csv")

# Display the first 5 rows
print(df.head())

# Load the dataset
df = pd.read_csv("advertising.csv")

# Display the first 5 rows
print("===== First 5 Rows =====")
print(df.head())

# Display the last 5 rows
print("\n===== Last 5 Rows =====")
print(df.tail())

# Display dataset information
print("\n===== Dataset Information =====")
print(df.info())

# Display dataset shape
print("\n===== Dataset Shape =====")
print(df.shape)

# Display column names
print("\n===== Column Names =====")
print(df.columns)

# Display statistical summary
print("\n===== Statistical Summary =====")
print(df.describe())

# Check missing values
print("\n===== Missing Values =====")
print(df.isnull().sum())

# Radio Advertisement vs Sales

plt.figure(figsize=(8,5))

sns.scatterplot(x="Radio", y="Sales", data=df)

plt.title("Radio Advertisement vs Sales")
plt.xlabel("Radio Advertisement Budget")
plt.ylabel("Sales")

plt.show()

# Newspaper Advertisement vs Sales

plt.figure(figsize=(8,5))

sns.scatterplot(x="Newspaper", y="Sales", data=df)

plt.title("Newspaper Advertisement vs Sales")
plt.xlabel("Newspaper Advertisement Budget")
plt.ylabel("Sales")

plt.show()

# Correlation Heatmap

plt.figure(figsize=(6,4))

sns.heatmap(df.corr(), annot=True, cmap="Blues")

plt.title("Correlation Heatmap")

plt.show()

# Features (Input)
X = df[['TV', 'Radio', 'Newspaper']]

# Target (Output)
y = df['Sales']

# Split the dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("Model trained successfully!")

# Predict Sales
y_pred = model.predict(X_test)

# Display first 5 predictions
print("\nActual Sales:")
print(y_test.head())

print("\nPredicted Sales:")
print(y_pred[:5])

# Evaluate the model

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)

# Save the trained model
joblib.dump(model, "sales_model.pkl")

print("\nModel saved successfully as sales_model.pkl")