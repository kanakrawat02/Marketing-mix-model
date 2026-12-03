# Marketing mix model
marketing mix model 
from pathlib import Path

FOLDER = Path.home() / "Downloads" / "Mamaearth_Assignment"
pip install pandas numpy statsmodels scikit-learn scipy matplotlib
import pandas as pd
from pathlib import Path

# Find the assignment folder in Downloads
FOLDER = Path.home() / "Downloads" / "Mamaearth_Assignment"

# Read the original data
df = pd.read_csv(FOLDER / "mmm_weekly_data.csv")

# 1. Check the size of the dataset
print("Number of rows and columns:")
print(df.shape)

# 2. Display the first five records
print("\nFirst five records:")
print(df.head())

# 3. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 4. Check duplicate records
print("\nDuplicate rows:")
print(df.duplicated().sum())

# 5. Check duplicate dates
print("\nDuplicate weeks:")
print(df["week_start"].duplicated().sum())

# 6. List advertising channels
channels = [
    "meta_spend",
    "google_search_spend",
    "youtube_spend",
    "influencer_spend",
    "tv_spend",
    "amazon_ads_spend"
]

# 7. Check negative spending
print("\nNegative spending:")
print((df[channels] < 0).sum())

# 8. Check suspiciously low Meta spending
print("\nSuspicious Meta spending:")
print(df[df["meta_spend"] < 1000][
    ["week_start", "meta_spend"]
])

# 9. Save the data quality report
report = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values
})

report.to_csv(
    FOLDER / "01_data_quality_report.csv",
    index=False
)

print("\nData checking completed!")

# Create advertising carryover
for channel in channels:

    previous_effect = 0
    adstock_values = []

    for current_spend in df[channel]:

        current_effect = current_spend + (0.5 * previous_effect)

        adstock_values.append(current_effect)

        previous_effect = current_effect

    df["adstock_" + channel] = adstock_values
    
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

FOLDER = Path.home() / "Downloads" / "Mamaearth_Assignment"

# Read the original data
df = pd.read_csv(FOLDER / "mmm_weekly_data.csv")

# Select advertising channels
channels = [
    "meta_spend",
    "google_search_spend",
    "youtube_spend",
    "influencer_spend",
    "tv_spend",
    "amazon_ads_spend"
]

# Select additional business factors
controls = [
    "festive_flag",
    "avg_discount_pct"
]

# Remove rows with missing values in required columns
df = df.dropna(
    subset=["revenue_inr"] + channels + controls
)

# Prepare the input variables
X = df[channels + controls]

# Add constant for regression
X = sm.add_constant(X)

# Revenue is our output variable
y = df["revenue_inr"]

# Run regression
model = sm.OLS(y, X).fit()

# Display results
print(model.summary())

# Save results
results = pd.DataFrame({
    "Variable": model.params.index,
    "Coefficient": model.params.values,
    "P_Value": model.pvalues.values
})

results.to_csv(
    FOLDER / "02_baseline_results.csv",
    index=False
)

print("\nR-squared:", model.rsquared)

print("\nBaseline analysis completed!")

import pandas as pd
import numpy as np
import statsmodels.api as sm

from pathlib import Path
from sklearn.metrics import mean_absolute_percentage_error

FOLDER = Path.home() / "Downloads" / "Mamaearth_Assignment"

df = pd.read_csv(FOLDER / "mmm_weekly_data.csv")

df["week_start"] = pd.to_datetime(df["week_start"])

df = df.sort_values("week_start")

# Remove exact duplicate records
df = df.drop_duplicates()

channels = [
    "meta_spend",
    "google_search_spend",
    "youtube_spend",
    "influencer_spend",
    "tv_spend",
    "amazon_ads_spend"
]

# Flag suspicious records instead of guessing corrections
bad_meta = df["meta_spend"] < 1000
negative_spend = (df[channels] < 0).any(axis=1)
missing_spend = df[channels].isnull().any(axis=1)

# Exclude questionable rows from this initial model
df = df.loc[
    ~(bad_meta | negative_spend | missing_spend)
].copy()

# Create advertising carryover (adstock)
# 50% of last week's effect carries into this week
for channel in channels:

    df["adstock_" + channel] = (
        df[channel]
        .ewm(alpha=0.5, adjust=False)
        .mean() * 2
    )

# Transform advertising spending
predictors = []

for channel in channels:

    name = "log_" + channel

    df[name] = np.log1p(df["adstock_" + channel])

    predictors.append(name)

# Include other factors that affect revenue
controls = [
    "avg_discount_pct",
    "price_index",
    "festive_flag",
    "marketplace_sale_flag",
    "competitor_promo_flag",
    "new_launch_flag",
    "brand_search_index",
    "organic_traffic_index"
]

# Remove remaining missing values
df = df.dropna(
    subset=["revenue_inr"] + predictors + controls
)

# Split data chronologically
split = int(len(df) * 0.8)

train = df.iloc[:split]
test = df.iloc[split:]

# Prepare model inputs
X_train = sm.add_constant(
    train[predictors + controls]
)

X_test = sm.add_constant(
    test[predictors + controls]
)

y_train = np.log(train["revenue_inr"])
y_test = test["revenue_inr"]

# Build the improved regression model
model = sm.OLS(y_train, X_train).fit()

# Predict revenue
predictions = np.exp(model.predict(X_test))

# Evaluate predictions on later weeks
error = mean_absolute_percentage_error(
    y_test,
    predictions
) * 100

print(model.summary())

print("\nTest MAPE:", round(error, 2), "%")

# Save model coefficients
coefficients = pd.DataFrame({
    "Variable": model.params.index,
    "Coefficient": model.params.values,
    "P_Value": model.pvalues.values
})

coefficients.to_csv(
    FOLDER / "03_better_model_results.csv",
    index=False
)

# Save actual and predicted revenue
comparison = pd.DataFrame({
    "Week": test["week_start"],
    "Actual Revenue": y_test,
    "Predicted Revenue": predictions
})

comparison.to_csv(
    FOLDER / "03_revenue_predictions.csv",
    index=False
)

# Save the 2025 average quarterly spend
original = pd.read_csv(FOLDER / "mmm_weekly_data.csv")
original["week_start"] = pd.to_datetime(original["week_start"])

data_2025 = original[
    original["week_start"].dt.year == 2025
]

average_spend = data_2025[channels].mean() * 13

average_spend.to_csv(
    FOLDER / "03_2025_channel_spend.csv"
)

print("\nImproved model completed!")

import pandas as pd
import numpy as np
import statsmodels.api as sm

from pathlib import Path
from sklearn.metrics import mean_absolute_percentage_error

FOLDER = Path.home() / "Downloads" / "Mamaearth_Assignment"

df = pd.read_csv(FOLDER / "mmm_weekly_data.csv")

df["week_start"] = pd.to_datetime(df["week_start"])

df = df.sort_values("week_start")

# Remove exact duplicate records
df = df.drop_duplicates()

channels = [
    "meta_spend",
    "google_search_spend",
    "youtube_spend",
    "influencer_spend",
    "tv_spend",
    "amazon_ads_spend"
]

# Flag suspicious records instead of guessing corrections
bad_meta = df["meta_spend"] < 1000
negative_spend = (df[channels] < 0).any(axis=1)
missing_spend = df[channels].isnull().any(axis=1)

# Exclude questionable rows from this initial model
df = df.loc[
    ~(bad_meta | negative_spend | missing_spend)
].copy()

# Create advertising carryover (adstock)
# 50% of last week's effect carries into this week
for channel in channels:

    df["adstock_" + channel] = (
        df[channel]
        .ewm(alpha=0.5, adjust=False)
        .mean() * 2
    )

# Transform advertising spending
predictors = []

for channel in channels:

    name = "log_" + channel

    df[name] = np.log1p(df["adstock_" + channel])

    predictors.append(name)

# Include other factors that affect revenue
controls = [
    "avg_discount_pct",
    "price_index",
    "festive_flag",
    "marketplace_sale_flag",
    "competitor_promo_flag",
    "new_launch_flag",
    "brand_search_index",
    "organic_traffic_index"
]

# Remove remaining missing values
df = df.dropna(
    subset=["revenue_inr"] + predictors + controls
)

# Split data chronologically
split = int(len(df) * 0.8)

train = df.iloc[:split]
test = df.iloc[split:]

# Prepare model inputs
X_train = sm.add_constant(
    train[predictors + controls]
)

X_test = sm.add_constant(
    test[predictors + controls]
)

y_train = np.log(train["revenue_inr"])
y_test = test["revenue_inr"]

# Build the improved regression model
model = sm.OLS(y_train, X_train).fit()

# Predict revenue
predictions = np.exp(model.predict(X_test))

# Evaluate predictions on later weeks
error = mean_absolute_percentage_error(
    y_test,
    predictions
) * 100

print(model.summary())

print("\nTest MAPE:", round(error, 2), "%")

# Save model coefficients
coefficients = pd.DataFrame({
    "Variable": model.params.index,
    "Coefficient": model.params.values,
    "P_Value": model.pvalues.values
})

coefficients.to_csv(
    FOLDER / "03_better_model_results.csv",
    index=False
)

# Save actual and predicted revenue
comparison = pd.DataFrame({
    "Week": test["week_start"],
    "Actual Revenue": y_test,
    "Predicted Revenue": predictions
})

comparison.to_csv(
    FOLDER / "03_revenue_predictions.csv",
    index=False
)

# Save the 2025 average quarterly spend
original = pd.read_csv(FOLDER / "mmm_weekly_data.csv")
original["week_start"] = pd.to_datetime(original["week_start"])

data_2025 = original[
    original["week_start"].dt.year == 2025
]

average_spend = data_2025[channels].mean() * 13

average_spend.to_csv(
    FOLDER / "03_2025_channel_spend.csv"
)

print("\nImproved model completed!")


import pandas as pd
import numpy as np

from pathlib import Path
from scipy.optimize import minimize

FOLDER = Path.home() / "Downloads" / "Mamaearth_Assignment"

# Total budget in crore
TOTAL_BUDGET = 16

channels = [
    "meta_spend",
    "google_search_spend",
    "youtube_spend",
    "influencer_spend",
    "tv_spend",
    "amazon_ads_spend"
]

# Read model results
results = pd.read_csv(
    FOLDER / "03_better_model_results.csv"
)

# Read average quarterly spending
baseline = pd.read_csv(
    FOLDER / "03_2025_channel_spend.csv",
    index_col=0
).iloc[:, 0]

# Convert rupees into crore
baseline = baseline / 10000000

# Get the estimated channel coefficients
coef = results.set_index("Variable")["Coefficient"]

weights = []

for channel in channels:

    name = "log_" + channel

    weights.append(max(coef.get(name, 0), 0))

weights = np.array(weights)

# Stop if the model cannot support a positive channel ranking
if weights.sum() == 0:
    raise ValueError(
        "No positive channel coefficients. "
        "Review the model before recommending a budget."
    )

# Normalise the weights
weights = weights / weights.sum()

# Minimum and maximum spending limits
minimum = np.array([
    baseline[channel] * 0.50
    for channel in channels
])

maximum = np.array([
    baseline[channel] * 1.50
    for channel in channels
])

# Starting budget based on 2025 spending
start = np.array([
    baseline[channel]
    for channel in channels
])

start = start * TOTAL_BUDGET / start.sum()

# Objective: maximise a diminishing-returns score
def objective(spending):

    return -np.sum(
        weights * np.sqrt(spending)
    )

# Total budget must equal 16 crore
constraints = [{
    "type": "eq",
    "fun": lambda spending:
        np.sum(spending) - TOTAL_BUDGET
}]

bounds = list(zip(minimum, maximum))

# Run optimisation
result = minimize(
    objective,
    start,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

if not result.success:
    raise ValueError(result.message)

# Prepare the recommendation
allocation = pd.DataFrame({
    "Channel": channels,
    "Current Quarterly Spend (Cr)": [
        baseline[channel] for channel in channels
    ],
    "Recommended Spend (Cr)": result.x
})

allocation["Change (%)"] = (
    allocation["Recommended Spend (Cr)"] /
    allocation["Current Quarterly Spend (Cr)"] - 1
) * 100

print("\nRECOMMENDED BUDGET ALLOCATION")
print(allocation.round(2))

print(
    "\nTotal Budget:",
    round(allocation["Recommended Spend (Cr)"].sum(), 2),
    "Crore"
)

allocation.to_csv(
    FOLDER / "04_budget_recommendation.csv",
    index=False
)

print("\nBudget allocation completed!")

import pandas as pd
from pathlib import Path

FOLDER = Path.home() / "Downloads" / "Mamaearth_Assignment"

# Read the model results
model = pd.read_csv(
    FOLDER / "03_better_model_results.csv"
)

# Read budget recommendation
budget = pd.read_csv(
    FOLDER / "04_budget_recommendation.csv"
)

# Read actual Meta experiment
lift = pd.read_csv(
    FOLDER / "lift_test_results.csv"
)

# Display model coefficients
print("\n1. MODEL RESULTS")
print(model)

# Display budget recommendation
print("\n2. BUDGET RECOMMENDATION")
print(budget)

# Display Meta experiment
print("\n3. META EXPERIMENT")
print(lift)

# Calculate total proposed spending
total = budget["Recommended Spend (Cr)"].sum()

print("\n4. TOTAL BUDGET")
print("Total spending:", round(total, 2), "Crore")

# Save final report tables
budget.to_csv(
    FOLDER / "05_final_budget_table.csv",
    index=False
)

model.to_csv(
    FOLDER / "05_final_model_table.csv",
    index=False
)

print("\nFinal results collected!")

