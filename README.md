# Simple-Linear-Regression
# regression_analysis.ipynb

# -----------------------------
# Simple Linear Regression – Marketing ROI Analysis
# -----------------------------

# Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

# -----------------------------
# Step 1: Load and Explore Dataset
# -----------------------------
df = pd.read_csv('/mnt/data/85334965-5736-457a-b8d4-a077e6872f84 (1).csv')

print("First 5 rows:")
display(df.head())
print("\nDataset Info:")
df.info()
print("\nSummary Statistics:")
display(df.describe())

# Handle missing values (if any)
df = df.dropna()  # or use df.fillna(method='ffill') as appropriate

# -----------------------------
# Step 2: Exploratory Data Analysis
# -----------------------------
# Pairplot for visualizing relationships
sns.pairplot(df)
plt.show()

# Correlation with Sales
corr_with_sales = df.corr()['Sales'].sort_values(ascending=False)
print("\nCorrelation with Sales:")
display(corr_with_sales)

# -----------------------------
# Step 3: Select Predictor
# -----------------------------
# Pick the variable most correlated with Sales
predictor = corr_with_sales.index[1]  # exclude 'Sales' itself
print(f"\nSelected Predictor for Simple Linear Regression: {predictor}")

# -----------------------------
# Step 4: Build Simple Linear Regression Model
# -----------------------------
X = df[[predictor]]
y = df['Sales']

# Add constant for OLS
X_const = sm.add_constant(X)
model = sm.OLS(y, X_const).fit()

print("\nModel Summary:")
print(model.summary())

# -----------------------------
# Step 5: Validate Regression Assumptions
# -----------------------------
residuals = model.resid
fitted = model.fittedvalues

# Linearity & Homoscedasticity
plt.scatter(fitted, residuals)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted Values")
plt.show()

# Normality of residuals
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.show()
sm.qqplot(residuals, line='45')
plt.title("QQ Plot of Residuals")
plt.show()

# -----------------------------
# Step 6: Interpret Coefficient
# -----------------------------
coef = model.params[predictor]
pval = model.pvalues[predictor]
r2 = model.rsquared

print(f"\nInterpretation:")
print(f"Holding all else constant, each additional $1K spent on {predictor} is associated with a ${coef:.2f} change in Sales.")
print(f"R-squared: {r2:.2f}, p-value: {pval:.4f}")

# -----------------------------
# Step 7: ROI-Based Recommendation
# -----------------------------
if pval < 0.05:
    print(f"\nRecommendation: Prioritize marketing spend on {predictor}, as it shows a statistically significant impact on Sales.")
else:
    print(f"\nRecommendation: The effect of {predictor} is not statistically significant. Consider evaluating other channels.")

# -----------------------------
# END OF ANALYSIS
# -----------------------------
