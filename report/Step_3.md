Our Machine Learning problem is a quantile regression problem. It is not an ordinary regression, because we are not trying to predict the mean value of tomorrow's return but its 1% quantile. This difference matters because the loss function is not symmetric: in our problem, underestimating a loss costs much more than overestimating it. A classic regression would optimise the mean, and therefore the wrong target.

For the input variables, we use 9 variables built from S&P 500 and VIX prices. We grouped them into four families:
- Returns: r, r_lag1, abs_r, which give the recent move and its magnitude
- Realised volatility: vol_5, vol_20, vol_60, which measure market agitation over three horizons
- Range: range, which is the intraday volatility
- Implied volatility: VIX, VIX_range, which give the market's expectation

Our EDA justifies this choice. The autocorrelogram shows that |r| remains clearly autocorrelated over several tens of days, whereas that of r is flat. We therefore cannot predict the direction of the market, but we can predict its agitation, and this is what makes these variables useful for VaR.

Our target variable is target, the log-return of the next day r(t+1). But the model does not predict this return directly: we seek to obtain its 1% conditional quantile.

The expected output is a continuous and negative value. This value corresponds to the loss threshold that the next day's return should not exceed, except one day in a hundred. This figure is usable by a risk manager to manage regulatory capital.

We use two evaluation criteria. The main measure is the pinball loss, which is the loss function of quantile regression, and its penalty is asymmetric. The violation rate is our second criterion: it is the proportion of days on which the realised loss exceeded the VaR, and we want it at 1%.

We aim to reduce the pinball loss compared with the baseline, which is at 0.000605, while keeping the overall violation rate between 0.7% and 1.5%. But our real criterion is to reduce the gap between the calm period and the crisis period, which today stands at 1.54% against 22.73% in March 2020.
