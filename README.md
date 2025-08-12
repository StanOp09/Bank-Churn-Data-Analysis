## Introduction
This dataset captures banking behavior and demographic information of customers with the goal of predicting customer churn — whether a customer is likely to leave the bank or stop using its services. Each row represents a unique customer, with attributes detailing their personal profile, financial activity, and account history over the past few months.

The dataset includes 21 features, categorised into:

📌 __Demographics:__ age, gender, dependents, occupation, and city provide insight into the customer's profile.

📌 __Account Details:__ vintage indicates how long the customer has been with the bank, and customer_nw_category reflects their net worth category.

📌 __Financial Behavior:__ Variables such as current_balance, credit, and debit transactions over the current and previous months, as well as average balances from previous quarters, help understand the customer's financial patterns.

📌 __Transactional Activity:__ last_transaction timestamp may reflect recent engagement with the bank, which is often indicative of churn risk.

📌 __Target Variable:__ The column churn is a binary indicator denoting whether the customer has churned (1) or not (0).

This dataset is useful for building predictive models to identify at-risk customers, enabling proactive retention strategies. It also provides opportunities for exploratory data analysis, feature engineering, and applying various machine learning techniques such as logistic regression, decision trees, and ensemble methods.
