# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1: Create dataset
data = {
    'Hours_Studied': [1,2,3,4,5,6,7,8,9,10],
    'Pass': [0,0,0,0,1,1,1,1,1,1]  # 0=Fail, 1=Pass
}
df = pd.DataFrame(data)

# Step 2: Split into features and label
X = df[['Hours_Studied']]
y = df['Pass']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Predictions
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Predictions:", y_pred)
print("Actual:", y_test.values)
print("Accuracy:", accuracy)

# Step 6: Predict new data
hours = [[7]]
prediction = model.predict(hours)
print(f"Prediction for {hours[0][0]} hours of study:", "Pass" if prediction[0]==1 else "Fail")

# Step 7: Visualization
plt.scatter(df['Hours_Studied'], df['Pass'], color='blue', label='Actual')
plt.xlabel('Hours Studied')
plt.ylabel('Pass (0=Fail, 1=Pass)')
plt.title('Hours Studied vs Pass Outcome')

# Plot model prediction curve
import numpy as np
X_range = np.linspace(0, 11, 100).reshape(-1,1)
y_prob = model.predict_proba(X_range)[:,1]  # probability of passing
plt.plot(X_range, y_prob, color='red', label='Prediction Probability')
plt.legend()
plt.show()
