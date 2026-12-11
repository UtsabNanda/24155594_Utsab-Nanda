
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. ENTER THE GIVEN DATA
# ==========================================

data = {
    'Y':  [35, 10, 9, 30, 20, 23, 28, 8, 29, 4,
           18, 14, 32, 6, 8, 37, 25, 15, 30, 10],

    'X1': [8.4, 2, 3.5, 10.4, 6.5, 6.2, 12.4, 7,
           5.8, 3, 6, 5.5, 9, 1.1, 2.1, 10, 7, 5,
           9.3, 4.4],

    'X2': [8, 6.5, 6.2, 5, 6.5, 7.3, 6.4, 6,
           6.1, 5.4, 7.3, 6.6, 6.5, 5.8, 7.1, 8.5,
           5.5, 5, 7.9, 4.5],

    'X3': [1, 8.5, 6.5, 1.5, 7.5, 4.5, 4, 10,
           3, 11, 4.5, 5.5, 2.5, 7, 9, 2,
           3, 4.5, 3, 7.9]
}

df = pd.DataFrame(data)

print("GIVEN DATA:")
print(df)

# ==========================================
# 2. SEPARATE DEPENDENT AND INDEPENDENT VARIABLES
# ==========================================

Y = df['Y'].values

X = df[['X1', 'X2', 'X3']].values

# Add a column of 1s for the intercept
X = np.column_stack((np.ones(len(X)), X))

# ==========================================
# 3. CALCULATE REGRESSION COEFFICIENTS
# ==========================================

coefficients = np.linalg.lstsq(X, Y, rcond=None)[0]

a = coefficients[0]
b1 = coefficients[1]
b2 = coefficients[2]
b3 = coefficients[3]

print("\nREGRESSION COEFFICIENTS:")
print("Intercept (a):", a)
print("Coefficient b1:", b1)
print("Coefficient b2:", b2)
print("Coefficient b3:", b3)

print("\nMULTIPLE REGRESSION EQUATION:")
print("Y = {:.4f} + {:.4f}X1 + {:.4f}X2 + {:.4f}X3"
      .format(a, b1, b2, b3))

# ==========================================
# 4. PREDICT Y VALUES
# ==========================================

predicted_Y = X @ coefficients

print("\nACTUAL AND PREDICTED VALUES:")
result = pd.DataFrame({
    'Actual Y': Y,
    'Predicted Y': predicted_Y
})

print(result.round(2))

# ==========================================
# 5. CALCULATE R-SQUARED
# ==========================================

ss_total = np.sum((Y - np.mean(Y)) ** 2)
ss_residual = np.sum((Y - predicted_Y) ** 2)

r_squared = 1 - (ss_residual / ss_total)

print("\nR-SQUARED:", round(r_squared, 4))

# ==========================================
# 6. GRAPH 1: ACTUAL VS PREDICTED VALUES
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(Y, predicted_Y, label="Predicted Values")

# Reference line for perfect predictions
minimum = min(Y.min(), predicted_Y.min())
maximum = max(Y.max(), predicted_Y.max())

plt.plot([minimum, maximum], [minimum, maximum],
         color='red', label="Perfect Prediction Line")

plt.xlabel("Actual Y Values")
plt.ylabel("Predicted Y Values")
plt.title("Actual vs Predicted Values")
plt.legend()
plt.grid(True)

plt.show()

# ==========================================
# 7. GRAPH 2: RESIDUAL PLOT
# ==========================================

residuals = Y - predicted_Y

plt.figure(figsize=(8, 5))

plt.scatter(predicted_Y, residuals)
plt.axhline(y=0, color='red', linestyle='--')

plt.xlabel("Predicted Y Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid(True)

plt.show()
