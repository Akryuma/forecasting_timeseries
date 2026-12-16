# Intraday Volatility Forecasting: Log-HAR vs. Deep Learning

## Summary

This project investigates the predictability of intraday volatility at a 30-minute horizon. We benchmark a linear Heterogeneous Autoregressive (HAR) model against a Non-Linear Neural Network (MLP).

Key Results:
- The Neural Network achieves a 51.36% R² in variance units, compared with 35.94% for the Linear model.
- We demonstrate that the linear model captures temporal direction, but fails to predict the magnitude of volatility spikes due to convexity bias and regime shifts
- Stability analysis (Linear model) reveals significant time-variation in market memory, justifying the use of adaptive non-linear models



Despite achieving nearly identical predictive performance in log-space, the neural network reduces out-of-sample squared forecasting errors by 24.1% on the original variance scale, suggesting that non-linear modelling may be particularly valuable when forecasting large variance movements.

## Methodology
### Data
- Underlying: Apple stock, with 5 min frequency.

- Variance Estimator: To improve the signal-to-noise ratio compared to standard squared returns, we utilize the **Parkinson Estimator**: $$\hat{\sigma}_t^2 = \frac{1}{4\ln2}(\ln H_t - \ln L_t)^2$$ where $H_t$ is the highest price of the underlying and $L_t$ the lowest during the considered period. 

    *We aggregate 5-minute variances to compute the 30-minute Realized Variance (RV).*
      
- Transformation: Targets and Features are Log-transformed ($\ln RV$) to handle the fat tails of volatility distributions.

### Models
#### A. Linear Model: Log-HAR

We implement the standard HAR specification (Corsi, 2009) augmented with diurnal seasonality features:

$$\ln(RV_{t+1}) = \beta_0 + \beta_h \ln RV_t^{(h)} + \beta_d \ln RV_t^{(d)} + \beta_w \ln RV_t^{(w)} + \text{TimeOfDay}_{t+1} + \epsilon_t$$

      
Inputs use the previous 30-minute variance and its averages over 13 (daily) and 65 (weekly) windows. Both models use the same New York time-of-day indicators, with the 09:30 window as reference.

### Data Challenges & Decisions

During the development phase, we addressed specific constraints inherent to high-frequency financial data:

1.  **Asset Class Selection (FX vs. Equity):**
    *   *Initial experiments on G10 FX (EURUSD).*
    *   Observation: The variance of hourly EURUSD returns proved too low relative to microstructure noise, resulting in a poor signal-to-noise ratio for linear modeling.
    *   **Decision:** We pivoted to single-stock equities (AAPL), where volatility clustering and diurnal seasonality are more pronounced and statistically significant.

2.  **Temporal Discontinuities:**
    *   *Challenge:* Financial time series are non-continuous (nights, weekends, holidays). Using standard calendar time would introduce large periods of zero activity or "jumps" that distort lag calculations.
    *   **Solution:** By filtering out non-trading timestamps and concatenating trading sessions, we compute lags over observed trading windows.

## Results & Performance

We evaluate models on an Out-of-Sample test set (chronological 70/30 split, no shuffling).
| Model | Log-Variance $R^2$ | Variance $R^2$ |
| :--- | :---: | :---: |
| **Linear HAR** | **65.40%** | 35.94% |
| **Neural Network** | 65.31% | **51.36%** |

### Interpretation
- **Linear model**: the linear HAR model successfully captures the temporal dynamics but struggles to predict the magnitude of volatility spikes. It systematically underestimates the mean (Jensen's inequality $\mathbb{E}[e^X] \ge e^{\mathbb{E}[X]}$).
- **MLP model**: The Neural Network maintains robust performance in Real-Space (51.36%). It appears to better capture the magnitude of large variance movements.

### Stability Analysis
To understand the limitations of the linear approach, we performed a Rolling OLS Regression on the HAR coefficients.
The Weekly Beta exhibits strong instability, dropping near zero during specific months. This may suggest a regime shift. In these periods, the additional predictive contribution of weekly variance appears marginal. A static linear model averages these regimes, leading to suboptimal predictions, whereas the NN adapts to the state variables.

![Rolling OLS Analysis](notebooks/images/rolling_ols.png)

## Conclusion
Improving volatility forecasting accuracy from 35.94% to 51.36% has direct actionable value for a trading desk:
- Algorithmic Execution: More precise intraday volatility curves allow for optimized indicators, reducing future market impacts
- Risk Management: Accurate prediction of tail variance improves intraday VaR (Value at Risk) calibration.

Future Work
- Exogenous Signals: Incorporating Order Book Imbalance (OBI) and Trade Flow to capture microstructure pressure.
- Loss Function: Training the NN with QLIKE (Patton, 2011) on variance forecasts to penalize underprediction more heavily than overprediction for equal percentage errors.
