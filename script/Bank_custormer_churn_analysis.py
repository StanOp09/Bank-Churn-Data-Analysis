#!/usr/bin/env python
# coding: utf-8

# # Analyzing Bank Custormer Churn Dataset

# ## Introduction
# This dataset captures banking behavior and demographic information of customers with the goal of predicting customer churn — whether a customer is likely to leave the bank or stop using its services. Each row represents a unique customer, with attributes detailing their personal profile, financial activity, and account history over the past few months.
# 
# The dataset includes 21 features, categorised into:
# 
# 📌 __Demographics:__ age, gender, dependents, occupation, and city provide insight into the customer's profile.
# 
# 📌 __Account Details:__ vintage indicates how long the customer has been with the bank, and customer_nw_category reflects their net worth category.
# 
# 📌 __Financial Behavior:__ Variables such as current_balance, credit, and debit transactions over the current and previous months, as well as average balances from previous quarters, help understand the customer's financial patterns.
# 
# 📌 __Transactional Activity:__ last_transaction timestamp may reflect recent engagement with the bank, which is often indicative of churn risk.
# 
# 📌 __Target Variable:__ The column churn is a binary indicator denoting whether the customer has churned (1) or not (0).
# 
# This dataset is useful for building predictive models to identify at-risk customers, enabling proactive retention strategies. It also provides opportunities for exploratory data analysis, feature engineering, and applying various machine learning techniques such as logistic regression, decision trees, and ensemble methods.

# In[ ]:


import pandas as pd


# ## Loading the dataset and getting a sense of the dataset

# In[ ]:


df = pd.read_csv('Reading_files_in_python/churn_prediction.csv')
df.head()


# In[ ]:


df.shape


# The dataset consists of **28,382 customer records with 21 features related to demographics, financial behavior, and account activity**.

# In[ ]:


df.columns


# Above are the features and can be categorised into the following:
# 
# 📌 **Demographics:** age, gender, dependents, occupation, and city provide insight into the customer's profile.
# 
# 📌 **Account Details:** vintage indicates how long the customer has been with the bank, and customer_nw_category reflects their net worth category.
# 
# 📌 **Financial Behavior:** Variables such as current_balance, credit, and debit transactions over the current and previous months, as well as average balances from previous quarters, help understand the customer's financial patterns.
# 
# 📌 **Transactional Activity:** last_transaction timestamp may reflect recent engagement with the bank, which is often indicative of churn risk.
# 
# 📌 **Target Variable:** The column churn is a binary indicator denoting whether the customer has churned (1) or not (0).

# ## Converting Data Types

# In[ ]:


df.dtypes


# 📌 **Numeric Features:**
# 
# vintage, age, customer_nw_category, branch_code, churn → discrete (int64)
# 
# <u>dependents **(should be converted to int64 datatype)**</u>, current_balance, previous_month_end_balance, average_monthly_balance_prevQ,
# average_monthly_balance_prevQ2, current_month_credit, previous_month_credit,
# current_month_debit, previous_month_debit, current_month_balance, previous_month_balance → continuous (float64)
# 
# 📌 **Categorical Features (object or encoded int):**
# 
# gender: Categorical (e.g., 'Male', 'Female')
# 
# occupation: Categorical (e.g., 'Salaried', 'Self-employed', student, etc.)
# 
# <u>city: Although it’s float64, it is the code for a city. **Should be treated as categorical.**</u>
# 
# branch_code: Looks like a numeric code, but could also be categorical (each branch is a unique group).
# 
# <u>customer_nw_category: Ranges from 1 - 3 so will be treated as categorical.</u>
# 
# 📌 **Date/Time:**
# 
# last_transaction: String (object) — should likely converted to datetime.

# In[ ]:


df.select_dtypes('object')


# In[ ]:


df['customer_nw_category'].unique()


# ### Converting dependents, city, gender and occupation to categorical values

# In[ ]:


df['dependents'] = df['dependents'].astype('Int64')
df['city'] = df['city'].astype('category')
df['gender'] = df.gender.astype('category')
df['occupation'] = df.occupation.astype('category')


# In[ ]:


df[['dependents','city', 'gender', 'occupation']].head()


# In[ ]:


df[['dependents','city', 'gender', 'occupation']].dtypes


# ### Converting last_transaction to datetime

# In[ ]:


df[['last_transaction']]


# In[ ]:


# create an instance for last_transaction
df['last_transaction'] = pd.to_datetime(df['last_transaction'])


# In[ ]:


# create columns for different parts of time
df['doy_ls_tran'] = df['last_transaction'].dt.day_of_year
df['woy_ls_tran'] = df['last_transaction'].dt.isocalendar().week
df['moy_ls_tran'] = df['last_transaction'].dt.month
df['dow_ls_tran'] = df['last_transaction'].dt.day_of_week


# In[ ]:


df[['last_transaction','doy_ls_tran', 'woy_ls_tran', 'moy_ls_tran', 'dow_ls_tran']].head()


# In order to help understand the dataset and help analyse the dataset effectively, the following datetime features were created.
# 
# | Column Name   | Description                                                                 |
# | ------------- | --------------------------------------------------------------------------- |
# | `doy_ls_tran` | **Day of Year** (1 to 365/366) — to help identify seasonality trends        |
# | `woy_ls_tran` | **Week of Year** (1 to 52/53) — useful for weekly patterns in transactions  |
# | `moy_ls_tran` | **Month of Year** (1 to 12) — helps find monthly churn patterns             |
# | `dow_ls_tran` | **Day of Week** (0 = Monday, 6 = Sunday) — captures weekday activity trends |
# 

# **Now that all categorical variables are converted effectively, it is time to deal with the continuous variables**

# ## Exploratory Data Anaylysis of Numerical Variables before Data Cleaning

# ### Creating a subset of dataset for exploring numerical variables

# In[ ]:


numerical_cols = df.select_dtypes(['int','float']).columns
numerical_cols


# #### Brief Description of Numerical Variables
# 🧍‍♂️ **Customer Profile**
# - vintage: Number of months the customer has been with the bank (tenure).
# - age: Age of the customer in years.
# - dependents: Number of dependents the customer has (can be fractional if derived or imputed).
# - customer_nw_category: Net worth category (e.g., 1 = Low, 2 = Medium, 3 = High).
# 
# 🏦 **Account and Financial Behavior**
# - branch_code: Code for the branch the customer is associated with (could be treated as categorical).
# - current_balance: Current account balance.
# - previous_month_end_balance: Balance at the end of the previous month.
# - average_monthly_balance_prevQ: Average monthly balance from the previous quarter.
# - average_monthly_balance_prevQ2: Average monthly balance from two quarters ago.
# - current_month_credit: Total credit (inflow) for the current month.
# - previous_month_credit: Total credit for the previous month.
# - current_month_debit: Total debit (outflow) for the current month.
# - previous_month_debit: Total debit for the previous month.
# - current_month_balance: Net balance after current month’s transactions.
# - previous_month_balance: Net balance after last month’s transactions.
# 
# 📅 **Date-Derived Features**
# - doy_ls_tran: Day of year when the last transaction occurred (1–365).
# - moy_ls_tran: Month of year of the last transaction (1–12).
# - dow_ls_tran: Day of week of last transaction (0 = Monday, 6 = Sunday).
# 
# 🎯 **Target Variable**
# - churn: Binary flag indicating whether the customer churned (1) or not (0).

# #### Min-Max Analysis
# - **Current Balance**

# In[ ]:


df[df['current_balance'] == df['current_balance'].min()]


# In[ ]:


df[df['current_balance'] == df['current_balance'].max()]


# **_Custormer with the least current balance is a retired 80 years old male who churned whereas the custrmer with the highest current balance is a self employed 90 years old who has not churned_**

# - **Current Month Debit**

# In[ ]:


df[df['current_month_debit'] == df['current_month_debit'].min()]


# In[ ]:


df[df['current_month_debit'] == df['current_month_debit'].max()]


# - **Age**

# In[ ]:


print(f"Minimum Age: {df['age'].min()}\t", f"Maximum Age: {df['age'].max()}")


# - **All Numerical Features**

# In[ ]:


df[numerical_cols].min()


# In[ ]:


df[numerical_cols].max()


# #### General Description of Numerical Features

# In[ ]:


df[numerical_cols].describe()


# - **Age**

# In[ ]:


print(df['age'].mean())
print(df[df['churn'] == 1]['age'].mean())
print(df['age'].median())


# **_The average and median age of custormers is 48 and 46 respectively. The average age those who churned is also 48_**

# - **Current balance**

# In[ ]:


print(df['current_balance'].mean())
print(df[df['churn'] == 1]['current_balance'].mean())
print(df['current_balance'].std())
print(df['current_balance'].var())


# **_The average age of custormers who churned is also 48_**

# ### Visualization Plots dataset for exploring numerical variables

# In[ ]:


import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# #### Age Distribution

# In[ ]:


plt.xlabel('churn_age')
sns.histplot(df[df['churn'] == 1]['age'], bins=10);
plt.title('Histogram Age Distribution of Custormers who Churned')


# In[ ]:


sns.distplot(df[df['churn'] == 1]['age'], hist=False);
plt.title('Age Density of Custormers who Churned')


# In[ ]:


sns.kdeplot(df[df['churn'] == 1]['age'], shade = True);
plt.title('Age Density of Custormers who Churned')


# In[ ]:


# Filter to get ages of churned customers
churn_age = df[df['churn'] == 1]['age']

# Calculate the mean and median age
mean_val = churn_age.mean()
median_val = churn_age.median()

# Calculate the standard deviation and define its range around the mean
std_dev = churn_age.std()
std_vals = [mean_val - std_dev, mean_val + std_dev]

# Initialize the plot with high resolution
plt.figure(dpi=140)

# Create a KDE plot of churned customer ages
sns.kdeplot(churn_age, shade=True, color="gray", label='Density')

# Add scatter plot points for the mean and median
plt.scatter([mean_val], [0.0004], color='red', s=50, label='Mean')
plt.scatter([median_val], [0.0004], color='blue', s=50, label='Median')

# Add lines for the standard deviation
plt.axvline(x=std_vals[0], color='black', linestyle='--', label='Std Dev Lower')
plt.axvline(x=std_vals[1], color='black', linestyle='--', label='Std Dev Upper')

# Set plot labels and title
plt.xlabel('Age')
plt.ylabel('Density')
plt.title('Distribution of Age Among Churned Customers')

# Show the legend
plt.legend()


# In[ ]:


churn_age = df[df['churn'] == 1]['age']
mean_val = churn_age.mean()
median_val = churn_age.median()
std_vals = mean_val - churn_age.std(), mean_val + churn_age.std()

mean_val, median_val, std_vals


# #### Q-Q Plot
# In order to assess the normality of age distribution, I used a Quantile-Quantile (Q-Q) plot. The Q-Q plot visually compares the age distribution a theoretical normal distribution. This helps determine whether the age variable is approximately normally distributed, which is important for many statistical analyses and modeling techniques.
# 
# In the plot:
# 
# - If the data points fall approximately along the reference line, the data is considered to be normally distributed.
# 
# - If the points deviate significantly—especially at the ends (tails)—it indicates skewness or heavy/light tails, suggesting that the distribution differs from normal.
# 
# Understanding the distribution of numerical features helps:
# 
# - Decide whether to apply transformations (like log or Box-Cox)
# 
# - Choose appropriate statistical tests (parametric vs non-parametric)
# 
# - Improve model performance by satisfying assumptions for certain algorithms

# In[ ]:


import statsmodels.api as sm


# In[ ]:


age = df.age
sm.qqplot(age, line='s')
plt.title('Q-Q Plot of Age Distribution')
plt.show()


# In[ ]:


print(f"Skewness: {age.skew():.2f}", f"\nKurtosis: {age.kurtosis():.2f}")


# #### Age Distribution: Skewness and Kurtosis Analysis
# To better understand the shape of the age distribution, I evaluated two key statistical properties:
# 
# Skewness: 0.33
# 
# Kurtosis: -0.17
# 
# The positive skewness (0.33) indicates that the age distribution is slightly right-skewed, meaning there are a few older customers pulling the distribution slightly to the right. However, since the value is close to zero (within the range of -0.5 to 0.5), the distribution is fairly symmetrical.
# 
# The negative kurtosis (-0.17) suggests that the distribution has lighter tails and a flatter peak compared to a normal distribution (platykurtic). This means the age variable has fewer extreme outliers and is less sharply peaked than a perfect bell curve.
# 
# Overall, the age variable appears to be reasonably close to normal, with only mild deviations in symmetry and tail weight.
# 
# **This supports its use in modeling without the immediate need for transformation, though further visual inspection is also recommended.**

# #### Vintage Distribution

# In[ ]:


v_mean = df.vintage.mean()
v_median = df.vintage.median()
v_mode = df.vintage.mode()

v_mean, v_median, v_mode


# In[ ]:


df[df['vintage'] == 2251].shape, df[df['vintage'] == 2260].shape


# **_The vintage distribution is bimodal distribution with modes at 2251 and 2260._**

# In[ ]:


plt.figure(dpi = 140)
sns.histplot(df['vintage'], kde=True)
plt.xlabel('Vintage')
plt.ylabel('Frequency')
plt.title('Histogram: Vintage')


# In[ ]:


vintage = df['vintage']

# Initialize the plot with high resolution
plt.figure(dpi=140)

# Create a KDE plot of churned customer ages
sns.kdeplot(vintage, shade=True, color="gray", label='Density')

# Add scatter plot points for the mean and median
plt.scatter([v_mean], [0], color='red', s=50, label='Mean')
plt.scatter([v_median], [0], color='blue', s=50, label='Median')
plt.scatter([v_mode[0]], [0], color='green', s=50, label='Mode1')
plt.scatter([v_mode[1]], [0], color='green', s=50, label='Mode2')

# Set plot labels and title
plt.xlabel('Vintage')
plt.ylabel('Frequency')
plt.title('KDE Plot with descriptives: Vintage of Customers')
plt.ylim()

# Show the legend
plt.legend()
plt.ylim(-0.00005)


# In[ ]:


sm.qqplot(vintage, line='s')
plt.show()


# In[ ]:


print(f"Skewness: {vintage.skew():.2f}", f"\nKurtosis: {vintage.kurtosis():.2f}")


# #### Vintage Distribution: Skewness and Kurtosis Analysis
# To examine the shape of the vintage distribution — which represents how long a customer has been with the bank — I evaluated two key statistical properties:
# 
# Skewness: -1.39
# 
# Kurtosis: 2.72
# 
# The negative skewness (-1.39) indicates that the distribution is left-skewed, meaning a large portion of customers have been with the bank for a longer period, while fewer customers have shorter tenures. This long tail on the left suggests there are relatively few new customers compared to long-standing ones.
# 
# The positive kurtosis (2.72) suggests the distribution is leptokurtic, with heavier tails and a sharper peak than a normal distribution. This implies that there are more customers clustered around a specific vintage value (or two, as previously seen with the bimodal result), along with some customers having significantly lower or higher vintage values.
# 
# Overall, the vintage variable shows a non-normal distribution with a clear left skew and pronounced peak, indicating that the majority of customers have similar tenures, with fewer customers at the extremes. 
# 
# **This insight can be helpful when exploring churn behavior over customer tenure, and transformations or binning may be useful for certain modeling approaches.**

# ### Univariate Analysis

# In[ ]:


df[['last_transaction', 'doy_ls_tran', 'woy_ls_tran', 'moy_ls_tran', 'dow_ls_tran']].dtypes


# In[ ]:


df['woy_ls_tran'] = df['woy_ls_tran'].astype('float')


# In[ ]:


df[['last_transaction', 'doy_ls_tran', 'woy_ls_tran', 'moy_ls_tran', 'dow_ls_tran']].dtypes


# #### Creating Groups

# In[ ]:


customer_info = ['customer_id','age', 'vintage']
current_month = ['current_balance', 'current_month_credit', 'current_month_debit', 'current_month_balance']
previous_month = ['previous_month_end_balance', 'previous_month_credit', 'previous_month_debit', 'previous_month_balance']
previous_quarters = ['average_monthly_balance_prevQ', 'average_monthly_balance_prevQ2']
transaction_date = ['doy_ls_tran', 'woy_ls_tran', 'moy_ls_tran', 'dow_ls_tran']


# #### Plotting Different Groups before Applying Standard Deviation

# In[ ]:


# UVA function

# def UVA_numeric(data, var_group):
#     size = len(var_group)
#     plt.figure(figsize=(7*size, 4), dpi=100)

#     for j, i in enumerate(var_group):
#         min_i = data[i].min()
#         max_i = data[i].max()
#         mean = data[i].mean()
#         median = data[i].median()
#         st_dev = data[i].std()
#         skew = data[i].skew()
#         kurt = data[i].kurtosis()

#         std_range = (mean - st_dev, mean + st_dev)

#         # Plot
#         plt.subplot(1, size, j + 1)
#         sns.kdeplot(data[i], shade=True)
#         sns.lineplot(x=std_range, y=[0, 0], color='black', label='±1 Std Dev')
#         sns.scatterplot(x=[min_i, max_i], y=[0, 0], color='orange', label='Min/Max')
#         sns.scatterplot(x=[mean], y=[0], color='red', label='Mean')
#         sns.scatterplot(x=[median], y=[0], color='blue', label='Median')

#         plt.xlabel(i, fontsize=12)
#         plt.ylabel('Density')
#         plt.title(
#             f'std_dev: ±{round(st_dev, 2)}\nkurtosis: {round(kurt, 2)}, skew: {round(skew, 2)}\n'
#             f'range: {round(min_i, 2)} - {round(max_i, 2)}\nmean: {round(mean, 2)}, median: {round(median, 2)}',
#             fontsize=10
#         )
#         plt.tight_layout()

#     plt.show()

def UVA_numeric(data, var_group):
    size = len(var_group)
    plt.figure(figsize=(7*size, 5), dpi=100)

    # Looping for each variable
    for j, i in enumerate(var_group):
        min_i = data[i].min()
        max_i = data[i].max()
        mean = data[i].mean()
        median = data[i].median()
        st_dev = data[i].std()
        skew = data[i].skew()
        kurt = data[i].kurtosis()

        # Calculating points for standard deviation
        points = [mean - st_dev, mean + st_dev]

        # Plotting each variable with their info
        plt.subplot(1, size, j+1)
        # plt.ylim(-0.5)
        sns.kdeplot(data[i], shade=True, )
        plt.axvline(x=points[0], color='black', linestyle='--', label='Std Dev Lower')
        plt.axvline(x=points[1], color='black', linestyle='--', label='Std Dev Upper')
        plt.scatter([min_i, max_i], [0, 0], color='orange', s=100, label='Min/Max')  # Using matplotlib's scatter for clarity
        plt.scatter([mean], [0], color='red', s=100, label='Mean')  # Same here
        plt.scatter([median], [0], color='blue', s=100, label='Median')  # And here
        plt.xlabel('{}'.format(i), fontsize=20)
        plt.ylabel('Density')
        plt.title('Std. Dev = {}; Kurtosis = {};\nSkew = {}; Range = [{} - {}]\nMean = {}; Median = {}'.format(
            round(st_dev, 2), round(kurt, 2), round(skew, 2), round(min_i, 2), round(max_i, 2), round(mean, 2), round(median, 2)))
        plt.legend()

    plt.tight_layout()


# In[ ]:


UVA_numeric(df, customer_info)


# In[ ]:


UVA_numeric(df, current_month)


# In[ ]:


UVA_numeric(df, previous_month)


# In[ ]:


UVA_numeric(df, previous_quarters)


# In[ ]:


UVA_numeric(df, transaction_date)


# #### Plotting Current Month After Applying Standard Deviation

# In[ ]:


# apply standard deviation to remove outliers
factor = 1

cm_df = df[current_month]

# filtering using the standard deviation
cm_df = cm_df[cm_df['current_balance'] < factor*cm_df['current_balance'].std()]
cm_df = cm_df[cm_df['current_month_balance'] < factor*cm_df['current_month_balance'].std()]
cm_df = cm_df[cm_df['current_month_credit'] < factor*cm_df['current_month_credit'].std()]
cm_df = cm_df[cm_df['current_month_debit'] < factor*cm_df['current_month_debit'].std()]

# checking how many points are removed
len(df), len(cm_df), len(df)-len(cm_df)


# In[ ]:


UVA_numeric(cm_df, current_month)


# # Exploring Categorical Variables

# ## Mode & Discrete Distributions

# ### Basic distribution

# In[ ]:


df.select_dtypes('category').dtypes


# In[ ]:


# Gender distribution
df['gender'].value_counts()


# In[ ]:


# Gender proportion
# df['gender'].value_counts()/sum(df.gender.value_counts().values)
df['gender'].value_counts(normalize=True)


# In[ ]:


import math


# In[ ]:


print(f"Male Percentage: {math.ceil(df['gender'].value_counts(normalize=True)[0]*100)}%")
print(f"Female Percentage: {math.floor(df['gender'].value_counts(normalize=True)[1]*100)}%")


# In[ ]:


math.trunc(df['gender'].value_counts(normalize=True)[1]*100)


# In[ ]:


# number of categories of occupation
df.occupation.unique()


# In[ ]:


df['occupation'].mode()


# In[ ]:


df['occupation'].value_counts()


# In[ ]:


df['occupation'].value_counts(normalize=True)


# ### Bernouli Distribution
# #### Gender Distribution of Churned Custormers

# In[ ]:


df[df['churn'] == 1]['gender'].value_counts()


# In[ ]:


df[df['churn'] == 1]['gender'].value_counts(normalize=True).values


# In[ ]:


plt.figure(dpi=140)
ax = sns.barplot(x=df[df['churn'] == 1]['gender'].value_counts().index, y=df[df['churn'] == 1]['gender'].value_counts().values)
plt.title('Gender Distribution of Churned Custormers')
plt.xlabel('Gender')

for p in ax.patches:
    ax.annotate('{:1.0f}'.format(p.get_height()), (p.get_x()+0.4, p.get_height()), ha='center', va= 'bottom', color = 'black')


# In[ ]:


plt.figure(dpi=140)
ax = sns.barplot(x=df[df['churn'] == 1]['gender'].value_counts().index, y=df[df['churn'] == 1]['gender'].value_counts(normalize=True).values)
plt.title('Gender Distribution of Churned Custormers')
plt.xlabel('Gender')

for p in ax.patches:
    ax.annotate('{:1.2f}'.format(p.get_height()), (p.get_x()+0.4, p.get_height()), ha='center', va= 'bottom', color = 'black')


# #### Occupation Distribution of Churned Custormers

# In[ ]:


df[df['churn'] == 1]['occupation'].value_counts()


# In[ ]:


df[df['churn'] == 1]['occupation'].value_counts()


# In[ ]:


plt.figure(dpi=140)

ax = sns.barplot(x=df[df['churn'] == 1]['occupation'].value_counts().index, y = df[df['churn'] == 1]['occupation'].value_counts().values)
plt.xlabel('Occupation')

# need to learn this
for p in ax.patches:
    ax.annotate('{:1.0f}'.format(p.get_height()), (p.get_x()+0.4, p.get_height()), ha = 'center', va = 'bottom', color = 'black')


# In[ ]:


plt.figure(dpi=140)

ax = sns.barplot(x=df[df['churn'] == 1]['occupation'].value_counts().index, y = df[df['churn'] == 1]['occupation'].value_counts(normalize=True).values)
plt.xlabel('Occupation')

# need to learn this
for p in ax.patches:
    ax.annotate('{:1.3f}'.format(p.get_height()), (p.get_x()+0.4, p.get_height()), ha = 'center', va = 'bottom', color = 'black')


# In[ ]:


df.select_dtypes(exclude=['int64', 'Int64', 'float', 'datetime64[ns]']).dtypes


# #### Conversion of Columns to Categorical Data Type
# In this dataset, several columns represent qualitative or discrete variables that do not carry intrinsic numerical meaning but are instead identifiers or labels. To optimize memory usage and prepare the data for analysis or modeling, these columns were explicitly converted to the category data type.
# 
# 1. **gender, occupation, city:**
# These columns contain nominal categorical data, where values are labels without any order (e.g., Male/Female, job titles, or city names). Encoding them as category improves memory efficiency and simplifies preprocessing steps for machine learning models.
# 
# 2. **customer_nw_category:**
# Although represented as numbers (e.g., 1, 2, 3), this feature classifies customers into non-continuous groups based on net worth. These groups are qualitative, so treating them as categories is more appropriate than as numerical values.
# 
# 3. **branch_code:**
# Each branch is identified with a unique code, functioning as a label rather than a numeric value. Converting it to category ensures models don’t mistakenly interpret branch codes as continuous variables.
# 
# 4. **churn:**
# Churn indicates whether a customer has exited (1) or remained (0). Although it’s binary, it is still categorical in nature (yes/no outcome), so encoding it as a category helps clarify its meaning and makes it compatible with categorical analysis tools.
# 
# 

# In[ ]:


df['gender'] = df['gender'].astype('category')
df['occupation'] = df['occupation'].astype('category')
df['city'] = df['city'].astype('category')
df['customer_nw_category'] = df['customer_nw_category'].astype('category')
df['branch_code'] = df['branch_code'].astype('category')
df['churn'] = df['churn'].astype('category')


# In[ ]:


df.select_dtypes(exclude=['int64', 'Int64', 'float', 'datetime64[ns]']).dtypes


# ##### Grouping Categorical Variables
# - customer_info = gender, occupation, customer_nw_category
# - account_info = city, branch_code
# - churn

# In[ ]:


# def UVA_category(data, var_group):

#     # setting figure size
#     size = len(var_group)
#     plt.figure(figsize=(7*size, 5), dpi = 100)

#     # iterating over all variables
#     for j, i in enumerate(var_group):
#         norm_count = data[i].value_counts(normalize = True)
#         n_uni = data[i].nunique()

#         # Plotting the variables with each info
#         plt.subplot(1, size, j+1)
#         sns.barplot(norm_count, norm_count.index, order=norm_count.index)
#         plt.xlabel('fraction', fontsize = 20)
#         plt.ylabel('{}'.format(i), fontsize = 20)
#         plt.title('n_uniques = {} \n valuecounts \n {};'.format(n_uni, norm_count))

def UVA_category(data, var_group):

    size = len(var_group)
    plt.figure(figsize=(7*size, 5), dpi=100)

    for j, i in enumerate(var_group):
        norm_count = data[i].value_counts(normalize=True)
        n_uni = data[i].nunique()

        # Plotting the variables with each info
        plt.subplot(1, size, j+1)

        # Correcting the barplot call to use x and y parameters
        sns.barplot(x=norm_count.values, y=norm_count.index, order=norm_count.index)
        plt.xlabel('Fraction', fontsize=20)
        plt.ylabel('{}'.format(i), fontsize=20)
        plt.title('n_uniques = {}\nValue Counts \n{}'.format(n_uni, norm_count.to_string()))

    plt.tight_layout()  


# In[ ]:


UVA_category(df, ['occupation', 'gender', 'customer_nw_category'])


# In[ ]:


UVA_category(df, ['churn'])


# ##### Missing Values

# In[ ]:


df.isnull().sum()


# In[ ]:


df.shape


# # Outliers
# - **68-95-99.7 Rule (Empirical Rule for Normal Distribution).**
# 
#     This rule applies to data that follows a normal distribution (bell-shaped curve):
#     - 68% of the data falls within ±1 standard deviation of the mean.
#     - 95% of the data falls within ±2 standard deviations of the mean.
#     - 99.7% of the data falls within ±3 standard deviations of the mean.
#     - Any point beyond 3 standard deviations from the mean is considered an extreme outlier.
# 
# - **Interquartile range (IQR)**
# 
#     The IQR measures the middle 50% of the data and is defined as:
# 
#     IQR = Q3 - Q1
#     - Q1 (1st Quartile): 25% of data is below this value
#     - Q3 (3rd Quartile): 75% of data is below this value
# 
#     Any value that lies:
#   
#     - Below Q1 − 1.5 × IQR or
#     - Above Q3 + 1.5 × IQR
# 
#     …is considered an outlier.

# In[ ]:


# def UVA_outlier(data, var_group, include_outlier = True):
#     size = len(var_group)
#     plt.figure(figsize= (7*size, 4), dpi = 100)

#     # looping through each variable
#     for j,i in enumerate(var_group):

#         # calculating descriptive variables
#         quant_25 = data[i].quantile(0.25)
#         quant_75 = data[i].quantile(0.75)
#         IQR = quant_75 - quant_25
#         med = data[i].median()
#         whis_low = med - (1.5*IQR)
#         whis_high = med + (1.5*IQR)

#         # calculating number of outliers
#         outlier_high = len(data[i][data[i] > whis_high])
#         outlier_low = len(data[i][data[i] < whis_low])

#         if include_outlier == True:
#             print(include_outlier)

#             # plotting every variable with their info
#             plt.subplot(1, size, j+1)
#             sns.boxplot(data[i], orient='v')
#             plt.ylabel('{}'.format(i))
#             plt.title('With Outliers\nIQR = {}; Median = {} \n 2nd, 3rd Quartile = {};\n Outlier (low/high) = {} \n'.format(round(IQR, 2),
#                                                                                                                   round(med, 2),
#                                                                                                                   round(quant_25,2),
#                                                                                                                               round(outlier_low, outlier_high)))
#         else:
#             data2 = data[var_group][:]
#             data2[i]data2[i] > whis_high = whis_high+1
#             data2[i]data2[i] > whis_low = whis_low-1

#             # plotting without outliers
#             plt.subplot(1, size, j+1)
#             sns.boxplot(data2[i], orient='v')
#             plt.ylabel('{}'.format(i))
#             plt.title('Without Outliers\nIQR = {}; Median = {} \n 2nd, 3rd Quartile = {};\n Outlier (low/high) = {} \n'.format(round(IQR, 2),
#                                                                                                                   round(med, 2),
#                                                                                                                   round(quant_25,2),
#                                                                                                                               round(outlier_low, outlier_high)))

def UVA_outlier(data, var_group, include_outlier=True):
    size = len(var_group)
    plt.figure(figsize=(7*size, 4), dpi=100)

    # Looping through each variable
    for j, i in enumerate(var_group):

        # Calculating descriptive variables
        quant_25 = data[i].quantile(0.25)
        quant_75 = data[i].quantile(0.75)
        IQR = quant_75 - quant_25
        med = data[i].median()
        whis_low = quant_25 - (1.5 * IQR)
        whis_high = quant_75 + (1.5 * IQR)

        # Calculating number of outliers
        outlier_high = data[i][data[i] > whis_high].count()
        outlier_low = data[i][data[i] < whis_low].count()

        # Plotting every variable with their info
        plt.subplot(1, size, j+1)
        if include_outlier:
            sns.boxplot(data[i], orient='v')
            plt.title(f'With Outliers\nIQR = {IQR:.2f}; Median = {med:.2f}\n'
                      f'25th, 75th Quantiles = {quant_25:.2f}, {quant_75:.2f}\n'
                      f'Outliers (low/high) = {outlier_low}, {outlier_high}')
        else:
            # Handling outliers by capping
            capped_data = data[i].clip(lower=whis_low, upper=whis_high)
            sns.boxplot(capped_data, orient='v')
            plt.title(f'Without Outliers\nIQR = {IQR:.2f}; Median = {med:.2f}\n'
                      f'25th, 75th Quantiles = {quant_25:.2f}, {quant_75:.2f}\n'
                      f'Outliers (low/high) = {outlier_low}, {outlier_high}')

        plt.ylabel(f'{i}')

    plt.tight_layout()


# In[ ]:


UVA_outlier(df, current_month)


# In[ ]:


UVA_outlier(df, current_month, include_outlier=False)


# In[ ]:


UVA_outlier(df, previous_month)


# In[ ]:


UVA_outlier(df, previous_month, False)


# In[ ]:


UVA_outlier(df, previous_quarters)


# In[ ]:


UVA_outlier(df, previous_quarters, False)


# # Central Limit Theorem (CLT) and the Law of Large Numbers (LLN)

# In[ ]:


population = df['vintage']
sns.histplot(population, bins=10)


# In[ ]:


print(f"Mean of vintage custormers: {population.mean():.1f}")


# In[ ]:


population.sample(n=100).mean()


# In[ ]:


# initiate a list to hold means of different samples
sampled_means = []

# for 1000 times
for i in range(0,1000):
    sample_mean = population.sample(n=1000).mean()
    sampled_means.append(sample_mean)


# In[ ]:


sampled_means


# In[ ]:


print(f"The dataset is sampled 1000 times giving us {len(sampled_means)} means.")


# In[ ]:


sns.histplot(sampled_means, bins=10);


# In[ ]:


sns.kdeplot(sampled_means)


# In[ ]:


pd.Series(sampled_means).mean()


# In[ ]:


error = abs(population.mean() - pd.Series(sampled_means).mean())
error

