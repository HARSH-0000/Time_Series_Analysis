#!/usr/bin/env python
# coding: utf-8

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import warnings
warnings.filterwarnings('ignore')
from pandas import DataFrame
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import statsmodels.api as sm
import statsmodels.tsa.api as smt
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf

# Dickey Fuller Test Function
def test_stationarity(timeseries):
    # Perform Dickey-Fuller test:
    print('Results of Dickey-Fuller Test:')
    print ("==============================================")
    
    #Plotting rolling statistics:
    movingAverage=timeseries.rolling(window=12).mean()
    movingSTD=timeseries.rolling(window=12).std()
    orig=plt.plot(timeseries, color='blue', label='Original')
    mean=plt.plot(movingAverage, color='red', label='Rolling Mean')
    std=plt.plot(movingSTD, color='black', label='Rolling Std')
    plt.legend(loc='best')
    plt.title('Rolling Mean & STD')
    plt.show()

    dftest = adfuller(timeseries, autolag='AIC')
    dfoutput = pd.Series(dftest[0:4], index=['Test Statistic', 'p-value', '#lags Used', 'Number of Observations Used'])
    for key, value in dftest[4].items():
        dfoutput['Critical Value (%s)'%key] = value
    print(dfoutput)

# Load Data
df = pd.read_csv('Stock-Market-Prediction-Using-Time-Series-Analysis-master/Dataset/AAPL.csv', parse_dates=['Date'])
print(df.head(3))
print (df.describe())
print ("=============================================================")
print (df.dtypes)

df1 = df[['Date','Close']]
print(df1.head(3))

# Setting the Date as Index
df_ts = df1.set_index('Date')
df_ts.sort_index(inplace=True)
print (type(df_ts))
print (df_ts.head(3))
print ("========================")
print (df_ts.tail(3))

# Check for nulls
print(df_ts[df_ts.isnull()])
print(len(df_ts[df_ts.isnull()]))

df_ts = df_ts.sort_index()
print(df_ts.index)

# Fill nulls
df_ts.Close.fillna(method='pad', inplace=True)
print(df_ts[df_ts.Close.isnull()])
print(len(df_ts[df_ts.Close.isnull()]))

df_ts.plot()
plt.title('Original Time Series')
plt.show()

# Stationarity Check
ts = df_ts['Close']
test_stationarity(ts)

# Log Transform
ts_logScale=np.log(ts)
plt.plot(ts_logScale)
plt.title('Log Scale Time Series')
plt.show()

# Differencing with Moving Average
movingAverage=ts_logScale.rolling(window=12).mean()
movingSTD=ts_logScale.rolling(window=12).std()
plt.plot(ts_logScale)
plt.plot(movingAverage, color='red')
plt.title('Log Scale with Moving Average')
plt.show()

ts_LogScaleMinusMA=ts_logScale-movingAverage
ts_LogScaleMinusMA.dropna(inplace=True)
print(ts_LogScaleMinusMA.head(10))
test_stationarity(ts_LogScaleMinusMA)

# Differencing with Exponential Decay Weighted Average
exponentialDecayWeightedAverage=ts_logScale.ewm(halflife=12, min_periods=0, adjust=True).mean()
plt.plot(ts_logScale)
plt.plot(exponentialDecayWeightedAverage, color='red')
plt.title('Log Scale with Exponential Decay Weighted Average')
plt.show()

ts_LogScaleMinusExponentialDecayAverage= ts_logScale-exponentialDecayWeightedAverage
test_stationarity(ts_LogScaleMinusExponentialDecayAverage)

# Differencing with Shifting
ts_LogDiffShifting= ts_logScale-ts_logScale.shift()
plt.plot(ts_LogDiffShifting)
plt.title('Differencing by Shifting')
plt.show()

ts_LogDiffShifting.dropna(inplace=True)
test_stationarity(ts_LogDiffShifting)

# Decomposition
ts_logScale.dropna(inplace=True)
decomposition = seasonal_decompose(ts_logScale, model='additive', period=30)
trend =decomposition.trend
seasonal=decomposition.seasonal
residual=decomposition.resid

plt.subplot(411)
plt.plot(ts_logScale, label='Original')
plt.legend(loc='best')
plt.subplot(412)
plt.plot(trend, label='Trend')
plt.legend(loc='best')
plt.subplot(413)
plt.plot(seasonal, label='Seasonality')
plt.legend(loc='best')
plt.subplot(414)
plt.plot(residual, label='Residuals')
plt.legend(loc='best')
plt.tight_layout()
plt.show()

decomposedLogData=residual
decomposedLogData.dropna(inplace=True)
test_stationarity(decomposedLogData)

# ACF and PACF plots
lag_acf=acf(ts_LogDiffShifting, nlags=20)
lag_pacf=pacf(ts_LogDiffShifting, nlags=20, method='ols')

plt.subplot(121)
plt.plot(lag_acf)
plt.axhline(y=0, linestyle='--', color='gray')
plt.axhline(y=-1.96/np.sqrt(len(ts_LogDiffShifting)), linestyle='--', color='gray')
plt.axhline(y=1.96/np.sqrt(len(ts_LogDiffShifting)), linestyle='--', color='gray')
plt.title('Autocorrelation Function')

plt.subplot(122)
plt.plot(lag_pacf)
plt.axhline(y=0, linestyle='--', color='gray')
plt.axhline(y=-1.96/np.sqrt(len(ts_LogDiffShifting)), linestyle='--', color='gray')
plt.axhline(y=1.96/np.sqrt(len(ts_LogDiffShifting)), linestyle='--', color='gray')
plt.title('Partial Autocorrelation Function')
plt.tight_layout()
plt.show()

# ARIMA Model
model=ARIMA(ts_logScale, order=(1,1,1))
results_ARIMA = model.fit()
plt.plot(ts_LogDiffShifting)
plt.plot(results_ARIMA.fittedvalues, color='red')
plt.title('RSS: %.4f'% sum((results_ARIMA.fittedvalues-ts_LogDiffShifting)**2))
plt.show()

# Predictions
predicitons_ARIMA_diff=pd.Series(results_ARIMA.fittedvalues, copy=True)
print(predicitons_ARIMA_diff.head())

predicitons_ARIMA_diff_cumsum=predicitons_ARIMA_diff.cumsum()
print(predicitons_ARIMA_diff_cumsum.head())

predictions_ARIMA_log=pd.Series(ts_logScale.iloc[0], index=ts_logScale.index)
predictions_ARIMA_log=predictions_ARIMA_log.add(predicitons_ARIMA_diff_cumsum, fill_value=0)
print(predictions_ARIMA_log.head())

# Final Prediction Plot
predicitons_ARIMA=np.exp(predictions_ARIMA_log)
plt.plot(ts)
plt.plot(predicitons_ARIMA)
plt.title('Original vs ARIMA Predictions')
plt.show()

# Plot prediction with confidence interval
results_ARIMA.plot_predict(1,len(ts)+120)
plt.show()

# Forecast future values
forecast = results_ARIMA.forecast(steps=14)
print("Forecast for next 14 days:")
print(np.exp(forecast))




