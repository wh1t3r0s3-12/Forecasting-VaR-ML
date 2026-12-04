Data split

We then split the data into three parts. Each group of data has its own role. The training
set is used to fit the model's parameters, the coefficients that the model computes itself
from the data. The validation set is used to choose what the model does not choose: the
hyperparameters, the features, or the model itself. We compare the possible configurations
on this set. These steps cannot be carried out on the training set, because the most complex
model would always win by learning the noise by heart. The test set gives an estimate of
performance on data that has never been seen. This part of the data is used only once, at
the very end. If we chose the best configuration by looking at the test set, the final score
would no longer be a performance on unknown data. We use the validation set as the data we
use to choose the hyperparameters, and we do not touch the test set at this stage.

For the data split, we chose a chronological split and not a random one. Our data are a time
series. A random split would put days from 2020 or 2021 in the training set and earlier data
in the test set, which is not possible, because it would mean that the model learns from
future data. The scores would be good because of data leakage, and they would make no sense,
since in a real situation we do not have access to the future. Moreover, in our VaR case, the
risk model is used in real time every morning, using only past information. A random split
would give a situation that does not exist.

We therefore do not split by proportion but by date. In our situation, this date determines
which market regimes and past situations will be observable for the train, the validation and
the test. If we used a classic 80/20 split on our data, the test would start in July 2021 and
the COVID crash would be in the training set. However, the objective of our project is also to
look at the model's reaction to volatility shocks, so our test must contain at least one major
shock. By taking 2020 as the cut-off, it contains two: COVID and the 2022 rate shock. With this
split we obtain 1,731 test days, which is above the 250 days required for regulatory
backtesting that we mentioned in `Step_2.md`.

For the split between training and validation within the 2000-2020 data, we noticed that using
the 2016-2019 period for validation is not optimal, because it does not contain any major
crisis. If we tune hyperparameters on it and then evaluate on a stress period, we guarantee
nothing. We therefore chose to keep a single set, which we call development, from 2000 to 2019,
within which we will apply in the next notebook a `TimeSeriesSplit` that will create
training/validation pairs. The test set remains untouched until the final evaluation.

Baseline

For the baseline algorithm we selected, it is historical simulation over 250 days. The VaR for
day t is the empirical 1% quantile of the last 250 observed returns, which corresponds to the
2nd-3rd worst day of the past year. The one-day lag must not be overlooked, because the VaR
announced on the morning of day t only uses the information available up to the close of day
t−1, which is the real situation for a risk manager.


Why this baseline

We chose this baseline for several reasons. This algorithm is the method used by banks. It is
the point of comparison in the literature that we are seeking to analyse. It is the model we
chose to work on from our problem statement onwards. And finally, it assumes no distributional
form. Indeed, in the previous sections our EDA shows a kurtosis of 10.8 and an empirical 1%
quantile at −3.46%, whereas it is −2.79% for a normal distribution. A Gaussian baseline, as the
EDA shows, is disqualified.

We use a 250-day window because it is the Basel regulatory minimum and it is also the more
reactive of the two common options, which are 250 and 500 days. This choice makes the
demonstration more robust: if the baseline adjusts slowly even with the more reactive of the
two configurations, the limitation does not come from this parameter setting but from the
method itself.

Metrics

For the metrics, we use two. The pinball loss, which is the loss function specific to quantile
regression. It applies an asymmetric penalty: at 1%, the cost of underestimating a loss is much
higher than that of overestimating it. For this task, an RMSE would be unsuitable, because we
are not predicting a mean but an extreme quantile. This is the loss that the models will have
to minimise later on. The other metric is the violation rate, which is the proportion of days
on which the realised loss exceeded the VaR. The expected result is 1%: above it, the model
underestimates risk; below it, the model is too conservative and ties up capital unnecessarily.

We apply the split as explained above. The 250-day rolling window is computed on the full
series, then restricted to the test period. If it were computed on the test set alone, the
first 250 days would be lost because we would have no history, and with them the COVID crash,
which is precisely what we are trying to observe. This does not correspond to data leakage,
because we only look at past values.

The baseline results are reported in `notebooks/03_baseline.ipynb` and saved in
`results/metrics/`.

For the next step, the objective of the model is therefore not to improve the average pinball loss, but to reduce the gap between the calm period and the crisis period.
