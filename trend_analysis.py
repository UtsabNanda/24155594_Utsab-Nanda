
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# QUESTION 8: FIT THE EQUATION y = a + bx
# ==========================================

# Given data
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])

# Calculate slope and intercept
b, a = np.polyfit(x, y, 1)

# Calculate trend values
y_pred = a + b * x

print("QUESTION 8")
print("Intercept (a):", a)
print("Slope (b):", b)
print("Trend Equation: y = {:.2f} + {:.2f}x".format(a, b))

# Generate graph
plt.figure(figsize=(8, 5))

plt.scatter(x, y, label="Actual Values")
plt.plot(x, y_pred, color="red", label="Trend Line")

plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.title("Question 8 - Linear Trend")
plt.legend()
plt.grid(True)

plt.show()


# ==========================================
# QUESTION 9: SALES TREND AND FORECAST
# ==========================================

# Given sales data
years = np.array([2019, 2020, 2021, 2022, 2023])
sales = np.array([10, 12, 15, 14, 19])

# Assign coded time values
t = np.array([-2, -1, 0, 1, 2])

# Calculate slope and intercept
b, a = np.polyfit(t, sales, 1)

# Calculate trend values
trend = a + b * t

# Forecast sales for 2024
forecast = a + b * 3

print("\nQUESTION 9")
print("Trend Equation: Sales = {:.2f} + {:.2f}t".format(a, b))
print("Forecast Sales for 2024:", forecast, "thousand")

# Include 2024 in graph
all_years = np.append(years, 2024)
all_trend = np.append(trend, forecast)

# Generate graph
plt.figure(figsize=(8, 5))

plt.plot(years, sales, marker="o", label="Actual Sales")
plt.plot(all_years, all_trend, marker="o",
         linestyle="--", color="red", label="Trend Line")

plt.scatter(2024, forecast, color="green",
            marker="*", s=150, label="2024 Forecast")

plt.xlabel("Year")
plt.ylabel("Sales (in thousands)")
plt.title("Question 9 - Sales Trend and Forecast")
plt.xticks(all_years)
plt.legend()
plt.grid(True)

plt.show()
