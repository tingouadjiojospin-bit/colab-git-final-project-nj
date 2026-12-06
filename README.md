# Final Project: Forecasting Air Traffic at Canadian Airports (NAV CANADA data)

**Student:** NGOUADJIO Jospin

**Google Colab:** https://colab.research.google.com/drive/19eddnU9wJVKjRcFalYj-T7wDP5rm9t-b

## Problem

NAV CANADA runs the air traffic control towers and flight service stations of Canada. The number of take-offs and landings (aircraft movements) changes a lot from one month to another. It depends on the season and on events like COVID-19.

If we can forecast the traffic of each airport for the next months, it helps to:
- plan the number of air traffic controllers and their shifts;
- plan the airport staff and the maintenance;
- detect unusual changes in traffic early.

The task is a **time-series forecasting / regression** problem: predict the number of aircraft movements of an airport for the next month.

## Dataset

**Statistics Canada, table 23-10-0296-01:** *Aircraft movements, by class of operation and airport, airports with NAV CANADA services and other selected airports, monthly.*

- Public open data (Statistics Canada Open Licence), downloaded automatically by the notebook.
- 129 airports (with totals), monthly from **January 2019 to September 2026**.
- Classes: total, itinerant, local, civil local and military local movements.
- 211 values are not available (status "..").

## Steps in the notebook

1. **Loading** the data directly from Statistics Canada.
2. **Preprocessing:**
   - keep the total movements of each airport;
   - remove airports with less than 80 months of data;
   - interpolate small gaps;
   - log transformation of the target (very skewed);
   - outlier detection (most outliers are in the COVID-19 period, so they are kept with a `covid` flag).
3. **Exploration:**
   - national traffic over time (itinerant vs local);
   - top 10 airports;
   - seasonality heat map;
   - distribution of the target;
   - correlation of the features.
4. **Feature engineering:**
   - lags of 1, 2, 3 and 12 months;
   - 3-month rolling mean and growth vs last year;
   - month encoded with sine/cosine;
   - COVID flag and province (one-hot).
5. **Time-based split:** the last 12 months are the test set.
6. **Models:**
   - two baselines (last month, same month last year);
   - Ridge (L2), Lasso (L1), Random Forest and Gradient Boosting;
   - all tuned with GridSearchCV and TimeSeriesSplit (5 folds).
7. **Evaluation:**
   - RMSE, MAE, MAPE, WAPE and R² on the real scale;
   - predicted vs actual plot and error distribution;
   - permutation importance and feature selection (Lasso and top 6 features);
   - forecasts for Toronto, Vancouver, Montréal and Ottawa.
8. **Unsupervised learning:** K-Means clustering of the airports by their seasonal profile.
9. **Deployment in Colab:**
   - the best model is retrained on all the data, saved with joblib and loaded again;
   - a `forecast()` function predicts the next 1 to 12 months;
   - an interactive interface (ipywidgets) lets the user choose an airport and a number of months, then shows a chart and a table.

## How to run

Open the notebook in Google Colab and select **Runtime > Run all**. A CPU runtime is enough, and the full run takes about 5 minutes. The interface is in the last cell.

## Libraries

pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, ipywidgets
