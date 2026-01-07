
#Time series TP:
#TP Group: EL HACHIMI Mohamed Aymane
#          Yassine BERRADA
#          EL KIHEL Charaf-Eddine

#Import the libraries needed
install.packages("ggplot2")
install.packages("moments")
install.packages("rugarch")
install.packages("forecast")
install.packages("tseries")
install.packages("zoo")
install.packages("FinTS")
install.packages("e1071")
install.packages("quantmod")
install.packages("xts")
library(moments)
library(forecast)
library(rugarch)
library(tseries)
library(quantmod)
library(FinTS)
library(e1071)
library(xts)
library(zoo)
library(ggplot2)
# Importing the data and creation of the time series:
start_date <- "2022-01-01"
end_date <- "2024-08-31"
getSymbols(c("EURUSD=X", "GC=F"), src = "yahoo", from = start_date, to = end_date)
Euro <- na.omit(Cl(`EURUSD=X`))
Gold <- na.omit(Cl(`GC=F`))
# Plot Euro/USD time series
par(mfrow=c(1,2))
plot(Euro, main = "Euro/USD Exchange Rate", xlab = "Date", ylab = "Exchange Rate", col = "blue")
grid()
plot(Gold, main = "Gold/USD Exchange Rate", xlab = "Date", ylab = "Exchange Rate", col = "gold")
grid()
#Descriptive analysis for the data
boxplot(Euro, main="USD")
boxplot(Gold, main="Gold Price")
summary(Euro)
skewness(Euro)
kurtosis(Euro)
summary(Gold)
skewness(Gold)
kurtosis(Gold)
# Indentifying outliers:
#For Euro:
Q1 <- quantile(Euro, 0.25, na.rm = TRUE)
Q3 <- quantile(Euro, 0.75, na.rm = TRUE)
IQR_value_E <- IQR(Euro, na.rm = TRUE)
lower_threshold_E <- Q1 - 1.5 * IQR_value_E
upper_threshold_E <- Q3 + 1.5 * IQR_value_E
outliers_E <- Euro[Euro < lower_threshold_E | Euro > upper_threshold_E]
print(outliers_E)
#For Gold:
Q1 <- quantile(Gold, 0.25, na.rm = TRUE)
Q3 <- quantile(Gold, 0.75, na.rm = TRUE)
IQR_value_G <- IQR(Gold, na.rm = TRUE)
lower_threshold_G <- Q1 - 1.5 * IQR_value_G
upper_threshold_G <- Q3 + 1.5 * IQR_value_G
outliers_G <- Gold[Gold < lower_threshold_G | Gold > upper_threshold_G]
print(outliers_G)
#Tests to chech stationnarity:
#adf test:
adf.test(Euro)
adf.test(Gold)
#kpss test:
kpss.test(Euro)
kpss.test(Gold)
# Apply differencing to make the series stationary (e.g., first-order differencing)
diff_Euro <- na.omit(diff(Euro, differences = 1))
diff_Gold <- na.omit(diff(Gold, differences = 1))
#plot of the differenced series:
par(mfrow=c(1,2))
plot(diff_Euro, main = "Euro differenced serie ", xlab = "Date", ylab = "Exchange Rate", col = "blue")
grid()
plot(diff_Gold, main = "Gold differenced serie ", xlab = "Date", ylab = "Exchange Rate", col = "gold")
grid()
# Check stationarity again after differencing
#For Euro:
adf.test(diff_Euro)
kpss.test(diff_Euro)
#For Gold:
adf.test(diff_Gold)
kpss.test(diff_Gold)
#ACF and PACF of differenced series:
par(mfrow=c(2,2))
acf(diff_Euro, main="ACF of Euro Differenced Series")
pacf(diff_Euro, main="PACF of Euro Differenced Series")
acf(diff_Gold, main="ACF of Gold Differenced Series")
pacf(diff_Gold, main="PACF of Gold Differenced Series")
model_Euro <- auto.arima(diff_Euro)
model_Euro
model_Gold <- auto.arima(diff_Gold)
model_Gold
# Fit AR and MA models for Euro:
aic_values_Euro <- c()
bic_values_Euro <- c()
for (p in 0:2) {
  for (q in 0:5) {
    model <- arima(diff_Euro, order=c(p,0,q))
    aic_values_Euro <- c(aic_values_Euro, model$aic)
    bic_values_Euro <- c(bic_values_Euro, BIC(model))
  }
}
# Find the best models based on AIC/BIC
best_aic_Euro <- which.min(aic_values_Euro)
best_bic_Euro <- which.min(bic_values_Euro)
cat("Best ARMA Model for Euro (AIC):", best_aic_Euro, "\n")
cat("Best ARMA Model for Euro (BIC):", best_bic_Euro, "\n")
# Fit AR and MA models for Gold
aic_values_Gold <- c()
bic_values_Gold <- c()
for (p in 0:5) {
  for (q in 0:5) {
    model <- arima(diff_Gold, order=c(p,0,q))
    aic_values_Gold <- c(aic_values_Gold, model$aic)
    bic_values_Gold <- c(bic_values_Gold, BIC(model))
  }
}
# Find the best models based on AIC/BIC
best_aic_Gold <- which.min(aic_values_Gold)
best_bic_Gold <- which.min(bic_values_Gold)
cat("Best ARMA Model for Gold (AIC):", best_aic_Gold, "\n")
cat("Best ARMA Model for Gold (BIC):", best_bic_Gold, "\n")
# Best modeling using AIC/BIC:
B_model_Euro <- arima(diff_Euro, order=c(2,0,3))
B_model_Gold <- arima(diff_Gold, order=c(2,0,2))
# Residual analysis for Euro:
residuals_Euro <- residuals(model_Euro)
# Plot residuals
plot(residuals_Euro, main="Residuals of Euro", ylab="Residuals")
abline(h=0, col="red")
# ACF of residuals
acf(residuals_Euro, main="ACF of Residuals for Euro")
# Ljung-Box test
Box.test(residuals_Euro, lag=10, type="Ljung-Box")
# Residual analysis for Gold
residuals_Gold <- residuals(model_Gold)
# Plot residuals
plot(residuals_Gold, main="Residuals of Gold", ylab="Residuals")
abline(h=0, col="red")
# ACF of residuals
acf(residuals_Gold, main="ACF of Residuals for Gold")
# Ljung-Box test
Box.test(residuals_Gold, lag=10, type="Ljung-Box")

# Engle's ARCH test for Euro residuals
arch_test_Euro <- ArchTest(residuals_Euro)
print(arch_test_Euro)
# Engle's ARCH test for Gold residuals
arch_test_Gold <- ArchTest(residuals_Gold)
print(arch_test_Gold)
#Fittig ARCH(1) for residuals Euro/Gold:
arch_model_Euro <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 0)),
                              mean.model = list(armaOrder = c(0, 0), include.mean = FALSE))

fit_arch_Euro <- ugarchfit(spec = arch_model_Euro, data = residuals_Euro)
summary(fit_arch_Euro)
print(fit_arch_Euro)
arch_model_Gold <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 0)),
                              mean.model = list(armaOrder = c(0, 0), include.mean = FALSE))

fit_arch_Gold <- ugarchfit(spec = arch_model_Gold, data = residuals_Gold)
summary(fit_arch_Gold)
print(fit_arch_Gold)
# Ajuster un modèle GARCH(1,1) sur Euro
garch_model_Euro <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
                               mean.model = list(armaOrder = c(2, 3), include.mean = FALSE))

fit_garch_Euro <- ugarchfit(spec = garch_model_Euro, data = diff_Euro)
print(fit_garch_Euro)
summary(fit_garch_Euro)
garch_model_Gold <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
                               mean.model = list(armaOrder = c(2, 2), include.mean = TRUE))

fit_garch_Gold <- ugarchfit(spec = garch_model_Gold, data = diff_Gold)
print(fit_garch_Gold)
summary(fit_garch_Gold)
#Plot of the fitted values against the observed ones:
par(mfrow=c(1,1))
plot(fitted(fit_garch_Euro), type = "l", col = "blue", main = "Fitted vs observed values for Euro stationnary serie GARCH")
lines(diff_Euro, col = "red")
legend("topright", legend = c("Fitted values", "Observed values"), col = c("blue", "red"), lty = 1)
#gold
plot(fitted(fit_garch_Gold), type = "l", col = "blue", main = "Fitted vs observed values for stationnary Gold serie ")
lines(diff_Gold, col = "red")
legend("topright", legend = c("Fitted values", "Observed values"), col = c("blue", "red"), lty = 1)
#Checking the residuals of the GARCH model by Ljung-Box test:
ljung_box_Euro <- Box.test(residuals(fit_garch_Euro), lag = 10, type = "Ljung-Box")
print(ljung_box_Euro)
ljung_box_Gold <- Box.test(residuals(fit_garch_Gold), lag = 10, type = "Ljung-Box")
print(ljung_box_Gold)
# Forcasting with GARCH Model the next 20 observation:
garch_forecast_Euro <- ugarchforecast(fit_garch_Euro, n.ahead=20)
plot(garch_forecast_Euro, which = 1, main = "GARCH Forecasting for Euro")
garch_forecast_Gold <- ugarchforecast(fit_garch_Gold, n.ahead=20)
plot(garch_forecast_Gold, which = 1, main = "GARCH Forecasting for Gold")
# Extraction of differentiated forecasts:
predicted_diff_Euro <- as.numeric(fitted(garch_forecast_Euro))
predicted_diff_Gold <- as.numeric(fitted(garch_forecast_Gold))
# Reintegration of forecasts to recover predicted values in the original scale:
# We start from the last value of the undifferentiated series:
last_value_Euro <- as.vector(tail(Euro, 1))
last_value_Gold <- as.vector(tail(Gold, 1))
# Calculating cumulative forecasts to recover original values:
predicted_Euro <- cumsum(predicted_diff_Euro) + last_value_Euro
predicted_Gold <- cumsum(predicted_diff_Gold) + last_value_Gold
# Suppose that 'actual_euro' and 'actual_gold' contain the actual values for the next 20 days
# Retrieve data beyond August 31, 2024
start_date_future <- "2024-09-01"
end_date_future <- "2024-10-01"
getSymbols(c("EURUSD=X", "GC=F"), src = "yahoo", from = start_date_future, to = end_date_future)
# Extract the actual values for the period after August 31, 2024
actual_Euro <- na.omit(Cl(`EURUSD=X`))
actual_Gold <- na.omit(Cl(`GC=F`))
# Take the first 20 observations after August 31, 2024
actual_Euro <- head(actual_Euro, 20)
actual_Gold <- head(actual_Gold, 20)
#Comparison between prediction and reality
# Create a date index for the forecasted values (20 days after 2024-08-31)
forecast_dates <- seq(from = as.Date("2024-09-01"), by = "days", length.out = 20)
# Convert the predicted values into xts objects with the date index
predicted_Euro_xts <- xts(predicted_Euro, order.by = forecast_dates)
predicted_Gold_xts <- xts(predicted_Gold, order.by = forecast_dates)
# Ensure actual values are also xts objects (if not already)
actual_Euro_xts <- xts(actual_Euro, order.by = index(actual_Euro))
actual_Gold_xts <- xts(actual_Gold, order.by = index(actual_Gold))
#Plotting forecasted vs real values:
par(mfrow = c(1, 1)) 
plot(actual_Euro_xts, type = "l", col = "red", lty = 1, xlab = "Date", ylab = "Exchange Rate", 
     main = "Euro/USD: Forecast vs Actual", ylim = range(c(actual_Euro_xts, predicted_Euro_xts)))
lines(predicted_Euro_xts, col = "blue", lty = 2)
legend("topright", legend = c("Actual Values", "Forecasted Values"), col = c("red", "blue"), lty = 1:2)
# Plot the forecasted values and actual observations on the same graph for Gold/USD
plot(actual_Gold_xts, type = "l", col = "red", lty = 1, xlab = "Date", ylab = "Gold Price", 
     main = "Gold/USD: Forecast vs Actual", ylim = range(c(actual_Gold_xts, predicted_Gold_xts)))
lines(predicted_Gold_xts, col = "blue", lty = 2)
legend("topright", legend = c("Actual Values", "Forecasted Values"), col = c("red", "blue"), lty = 1:2)
# Calculate MSE and MAPE for Euro/USD:
MSE_Euro <- mean((predicted_Euro_xts - actual_Euro_xts)^2)
MSE_Euro
MAPE_Euro <- mean(abs((predicted_Euro_xts - actual_Euro_xts) / actual_Euro_xts)) * 100
MAPE_Euro
# Calculate MSE and MAPE for Gold/USD:
MSE_Gold <- mean((predicted_Gold_xts - actual_Gold_xts)^2)
MSE_Gold
MAPE_Gold <- mean(abs((predicted_Gold_xts - actual_Gold_xts) / actual_Gold_xts)) * 100
MAPE_Gold
# Specify a new GARCH model with increased volatility for Euro:
scenario_spec <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
                            mean.model = list(armaOrder = c(2, 3), include.mean = TRUE),
                            fixed.pars = list(omega = 0.0002, alpha1 = 0.15, beta1 = 0.80))  

# Fit the GARCH model for Euro with the new specification
fit_scenario_Euro <- ugarchfit(spec = scenario_spec, data = diff_Euro)  # Use original data

# Forecast with the GARCH model under the new scenario
garch_forecast_scenario_Euro <- ugarchforecast(fit_scenario_Euro, n.ahead = 20)

# Extract the forecasted values and convert to a vector
predicted_scenario_Euro <- as.numeric(fitted(garch_forecast_scenario_Euro))

# Calculate the cumulative sum of the forecasts to return to the original values
predicted_scenario_Euro_original <- cumsum(predicted_scenario_Euro) + last_value_Euro

# Convert to xts for plotting
forecast_dates <- seq(from = as.Date("2024-09-01"), by = "days", length.out = 20)
predicted_scenario_Euro_xts <- xts(predicted_scenario_Euro_original, order.by = forecast_dates)

# Plot the actual values and forecasted values under the new scenario for Euro/USD
par(mfrow = c(1, 1))  # Set the plotting area to 1 row, 1 column
plot(actual_Euro_xts, type = "l", col = "red", lty = 1, xlab = "Date", ylab = "Exchange Rate", 
     main = "Euro/USD: Forecast vs Actual vs Scenario", ylim = range(c(actual_Euro_xts, predicted_Euro_xts, predicted_scenario_Euro_xts)))

# Add original forecasted values
lines(predicted_Euro_xts, col = "blue", lty = 2)

# Add scenario forecasted values
lines(predicted_scenario_Euro_xts, col = "green", lty = 2)

# Add a legend for clarity
legend("topright", legend = c("Actual Values", "Original Forecast", "Scenario Forecast"), 
       col = c("red", "blue", "green"), lty = 1:2)

# Forecasting for Euro/USD using the ARMA/ARIMA model:
arma_forecast_Euro <- forecast(B_model_Euro, h = 20)
# Extract the forecasted values for Euro
predicted_arma_Euro <- as.numeric(arma_forecast_Euro$mean)
# Reintegrate the forecasts to the original scale
predicted_arma_Euro_original <- cumsum(predicted_arma_Euro) + last_value_Euro
# Convert to xts for plotting
predicted_arma_Euro_xts <- xts(predicted_arma_Euro_original, order.by = forecast_dates)
# Forecasting for Gold/USD using the ARMA/ARIMA model
arma_forecast_Gold <- forecast(B_model_Gold, h = 20)
# Extract the forecasted values for Gold
predicted_arma_Gold <- as.numeric(arma_forecast_Gold$mean)
# Reintegrate the forecasts to the original scale
predicted_arma_Gold_original <- cumsum(predicted_arma_Gold) + last_value_Gold
# Convert to xts for plotting
predicted_arma_Gold_xts <- xts(predicted_arma_Gold_original, order.by = forecast_dates)
# Plotting the forecasts with actual values for Euro/USD
par(mfrow = c(1, 1))  # Set the plotting area to 1 row, 1 column
plot(actual_Euro_xts, type = "l", col = "red", lty = 1, xlab = "Date", ylab = "Exchange Rate", 
     main = "Euro/USD: ARMA Forecast vs Actual vs GARCH Forecast", ylim = range(c(actual_Euro_xts, predicted_Euro_xts, predicted_arma_Euro_xts)))
lines(predicted_Euro_xts, col = "blue", lty = 2)           # GARCH forecast
lines(predicted_arma_Euro_xts, col = "green", lty = 2)    # ARMA forecast
legend("topright", legend = c("Actual Values", "GARCH Forecast", "ARMA Forecast"), 
       col = c("red", "blue", "green"), lty = 1:2)

# Plotting the forecasts with actual values for Gold/USD
plot(actual_Gold_xts, type = "l", col = "red", lty = 1, xlab = "Date", ylab = "Gold Price", 
     main = "Gold/USD: ARMA Forecast vs Actual vs GARCH Forecast", ylim = range(c(actual_Gold_xts, predicted_Gold_xts, predicted_arma_Gold_xts)))
lines(predicted_Gold_xts, col = "blue", lty = 2)           # GARCH forecast
lines(predicted_arma_Gold_xts, col = "green", lty = 2)     # ARMA forecast
legend("topright", legend = c("Actual Values", "GARCH Forecast", "ARMA Forecast"), 
       col = c("red", "blue", "green"), lty = 1:2)
# Calculate MSE and MAPE for Euro/USD:
MSE_arma_Euro <- mean((predicted_arma_Euro_xts - actual_Euro_xts)^2)
MSE_arma_Euro
MAPE_arma_Euro <- mean(abs((predicted_arma_Euro_xts - actual_Euro_xts) / actual_Euro_xts)) * 100
MAPE_arma_Euro
# Calculate MSE and MAPE for Gold/USD:
MSE_arma_Gold <- mean((predicted_arma_Gold_xts - actual_Gold_xts)^2)
MSE_arma_Gold
MAPE_arma_Gold <- mean(abs((predicted_arma_Gold_xts - actual_Gold_xts) / actual_Gold_xts)) * 100
MAPE_arma_Gold
