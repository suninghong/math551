"""
Modeling MSFT Stock Prices as Geometric Brownian Motion (GBM)
=============================================================

PURPOSE
-------
This script finds values of the drift (mu) and volatility (sigma) for which
Microsoft's historical stock price can be roughly described by a Geometric
Brownian Motion, and then checks that fit by simulating fake price histories
and comparing them to the real one.

THE MODEL
---------
GBM says the stock price at time t (measured in YEARS) is

    S(t) = S(0) * exp( (mu - sigma^2 / 2) * t  +  sigma * W(t) )

where W(t) is a standard Brownian motion, so W(t) ~ Normal(0, t).

Taking the natural log of both sides turns this into Brownian motion with
drift, which is much easier to work with:

    ln( S(t) / S(0) ) = (mu - sigma^2 / 2) * t  +  sigma * W(t)

THE KEY IDEA FOR ESTIMATING mu AND sigma
----------------------------------------
Define the daily log return on trading day i as

    r_i = ln( S_i / S_{i-1} )

One trading day is dt = 1/252 years (there are about 252 trading days in a
year). Under GBM, each r_i is an independent draw from

    r_i ~ Normal( mean = (mu - sigma^2/2) / 252,  variance = sigma^2 / 252 )

So if we compute the sample mean (r_bar) and sample variance (s^2) of the
real daily log returns, we can set them equal to the theoretical values and
solve (this is called the "method of moments"):

    sigma^2_hat = 252 * s^2
    mu_hat      = 252 * r_bar + sigma^2_hat / 2

In words: the size of the day-to-day fluctuations tells us sigma, and the
average daily growth (plus a correction term) tells us mu.

HOW TO RUN
----------
1. Put the MSFT CSV file in the same folder as this script.
2. Check that FILE_NAME, DATE_COLUMN and PRICE_COLUMN below match the CSV.
3. Run:  python msft_gbm_model.py
   (Requires the packages numpy, pandas and matplotlib.)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Settings you may need to change
# ---------------------------------------------------------------------------
FILE_NAME = "MSFT.csv"        # name of the data file
DATE_COLUMN = "date"          # column holding the dates
PRICE_COLUMN = "close"        # "Adj Close" accounts for stock splits and
                              # dividends; use "Close" if that is all you have
TRADING_DAYS_PER_YEAR = 252   # standard convention in finance
N_SIMULATIONS = 20            # how many fake price paths to draw
RANDOM_SEED = 42              # fixes the randomness so results are repeatable


def load_prices(file_name, date_col, price_col):
    """
    Read the CSV file and return the dates and prices in chronological order.

    Parameters
    ----------
    file_name : str
        Path to the CSV file of historical prices.
    date_col : str
        Name of the column containing dates.
    price_col : str
        Name of the column containing the closing price we want to model.

    Returns
    -------
    dates : numpy array of dates, oldest first
    prices : numpy array of floats, the price on each of those dates

    Notes
    -----
    Some downloaded files list the newest date first, so we sort by date to
    be safe. Rows with missing prices are dropped.
    """
    df = pd.read_csv(file_name, parse_dates=[date_col])
    if price_col not in df.columns:
        # Fall back to "Close" if "Adj Close" is not present.
        price_col = "Close"
    df = df.dropna(subset=[price_col]).sort_values(date_col)
    return df[date_col].values, df[price_col].astype(float).values


def daily_log_returns(prices):
    """
    Compute the daily log returns r_i = ln(S_i / S_{i-1}).

    Parameters
    ----------
    prices : numpy array
        Prices S_0, S_1, ..., S_n in chronological order.

    Returns
    -------
    numpy array of length n containing r_1, ..., r_n.

    Why logs?
    ---------
    Under GBM, prices grow by MULTIPLYING by a random factor each day.
    Taking logs turns multiplication into ADDITION, so the log price becomes
    a simple random walk (Brownian motion with drift). Each daily log return
    is then a normal random variable, which makes estimation easy.

    Example: if the price goes from 100 to 101, r = ln(1.01) ≈ 0.00995,
    which is very close to the ordinary "1% return".
    """
    return np.diff(np.log(prices))


def estimate_parameters(returns, days_per_year=TRADING_DAYS_PER_YEAR):
    """
    Estimate the annual drift mu and annual volatility sigma from daily
    log returns, using the method of moments.

    Parameters
    ----------
    returns : numpy array
        Daily log returns r_1, ..., r_n.
    days_per_year : int
        Number of trading days in a year (252 by convention).

    Returns
    -------
    mu : float
        Estimated annual drift (e.g. 0.20 means about 20% per year).
    sigma : float
        Estimated annual volatility (e.g. 0.30 means about 30% per year).

    Derivation
    ----------
    Theory says each daily log return has
        mean     = (mu - sigma^2/2) / 252
        variance = sigma^2 / 252
    We replace the theoretical mean and variance with the sample mean r_bar
    and sample variance s^2 of the real data, then solve:
        sigma^2 = 252 * s^2                 (from the variance equation)
        mu      = 252 * r_bar + sigma^2 / 2 (from the mean equation)

    The "+ sigma^2 / 2" term is the Ito correction: volatility drags down
    compounded growth (e.g. +10% then -10% leaves you at 0.99, not 1.00),
    so the average log return understates mu by exactly sigma^2 / 2.
    """
    r_bar = returns.mean()
    s2 = returns.var(ddof=1)  # ddof=1 gives the usual unbiased sample variance
    sigma = np.sqrt(days_per_year * s2)
    mu = days_per_year * r_bar + sigma ** 2 / 2
    return mu, sigma


def simulate_gbm_paths(S0, mu, sigma, n_days, n_paths,
                       days_per_year=TRADING_DAYS_PER_YEAR, seed=None):
    """
    Simulate fake stock price histories that follow GBM.

    Parameters
    ----------
    S0 : float
        Starting price (we use the real price on the first day).
    mu, sigma : float
        Annual drift and volatility.
    n_days : int
        Number of trading days to simulate after the starting day.
    n_paths : int
        Number of independent simulated histories.
    days_per_year : int
        Trading days per year, so one step is dt = 1 / days_per_year years.
    seed : int or None
        Random seed; fixing it makes the pictures reproducible.

    Returns
    -------
    numpy array of shape (n_paths, n_days + 1). Row k is one simulated
    price history S_0, S_1, ..., S_n.

    How it works
    ------------
    For each simulated day we draw a standard normal number Z and set
        daily log return = (mu - sigma^2/2) * dt + sigma * sqrt(dt) * Z
    This is exactly the distribution Normal((mu - sigma^2/2) dt, sigma^2 dt)
    that GBM predicts. Adding up the daily log returns gives the log price,
    and exponentiating gives the price itself.
    """
    rng = np.random.default_rng(seed)
    dt = 1 / days_per_year
    Z = rng.standard_normal((n_paths, n_days))
    daily = (mu - sigma ** 2 / 2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(daily, axis=1)              # running total of log returns
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])  # start at 0
    return S0 * np.exp(log_paths)


def plot_paths(dates, prices, paths, title):
    """
    Plot the real MSFT price (red) on top of simulated GBM paths (gray).

    The y-axis uses a LOG scale. On a log scale a GBM looks like a straight
    upward-sloping line with noise around it, so it is easier to judge
    whether the real data "looks like" the simulations. If the model is
    reasonable, the red line should wander around inside the gray cloud
    and wiggle by a similar amount.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(dates, paths.T, color="gray", alpha=0.35, linewidth=0.8)
    plt.plot(dates, prices, color="red", linewidth=2, label="MSFT (actual)")
    plt.yscale("log")
    plt.xlabel("Date")
    plt.ylabel("Price (log scale)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_return_histogram(returns):
    """
    Compare the distribution of real daily log returns with the normal
    distribution that GBM predicts.

    The bars are a histogram of the actual returns; the curve is a normal
    density with the same mean and variance. Usually the real data has a
    taller, narrower peak and "fatter tails" (more extreme days than the
    normal curve predicts). That is a known limitation of GBM and is worth
    mentioning in the write-up.
    """
    mean, var = returns.mean(), returns.var(ddof=1)
    x = np.linspace(returns.min(), returns.max(), 400)
    normal_curve = np.exp(-(x - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)

    plt.figure(figsize=(8, 5))
    plt.hist(returns, bins=80, density=True, alpha=0.6, label="Actual daily log returns")
    plt.plot(x, normal_curve, color="black", label="Normal curve predicted by GBM")
    plt.xlabel("Daily log return")
    plt.ylabel("Density")
    plt.title("Are MSFT daily log returns roughly normal?")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    """
    Run the full analysis:
      1. load the data,
      2. compute daily log returns,
      3. estimate mu and sigma,
      4. "check" the estimate by simulating paths with it,
      5. "guess and check" contrast: simulate with sigma halved and doubled
         to show those values clearly do NOT match reality,
      6. check the normality assumption with a histogram.
    """
    # Step 1: data
    dates, prices = load_prices(FILE_NAME, DATE_COLUMN, PRICE_COLUMN)
    years = (len(prices) - 1) / TRADING_DAYS_PER_YEAR
    print(f"Loaded {len(prices)} prices covering about {years:.1f} years of trading.")

    # Step 2: daily log returns
    r = daily_log_returns(prices)
    print(f"Sample mean of daily log returns:      {r.mean():.6f}")
    print(f"Sample std. dev. of daily log returns: {r.std(ddof=1):.6f}")

    # Step 3: parameter estimates
    mu, sigma = estimate_parameters(r)
    print(f"\nEstimated annual drift      mu    ≈ {mu:.4f}  ({mu*100:.1f}% per year)")
    print(f"Estimated annual volatility sigma ≈ {sigma:.4f}  ({sigma*100:.1f}% per year)")

    # How precise is mu? The standard error of the mean daily return is
    # s / sqrt(n); scaling to a year gives roughly sigma / sqrt(number of years).
    # This is usually large, i.e. mu is much harder to pin down than sigma.
    mu_se = sigma / np.sqrt(years)
    print(f"Approximate standard error of mu    ≈ {mu_se:.4f}  "
          f"(so mu is only known to within about ±{2*mu_se*100:.0f} percentage points)")

    # Step 4: simulate with the estimated parameters and compare
    n_days = len(prices) - 1
    paths = simulate_gbm_paths(prices[0], mu, sigma, n_days, N_SIMULATIONS, seed=RANDOM_SEED)
    plot_paths(dates, prices, paths,
               f"GBM simulations with mu={mu:.3f}, sigma={sigma:.3f} vs. actual MSFT")

    # Sanity check: simulated paths should have daily fluctuations of the
    # same size as the real data.
    sim_std = daily_log_returns(paths[0]).std(ddof=1)
    print(f"\nDaily std. dev. real vs. one simulated path: {r.std(ddof=1):.5f} vs {sim_std:.5f}")

    # Step 5: guess-and-check contrast with bad sigma values
    for factor in (0.5, 2.0):
        bad = simulate_gbm_paths(prices[0], mu, factor * sigma, n_days,
                                 N_SIMULATIONS, seed=RANDOM_SEED)
        plot_paths(dates, prices, bad,
                   f"Contrast: sigma = {factor} x estimate ({factor*sigma:.3f}) — "
                   f"fluctuations look {'too small' if factor < 1 else 'too large'}")

    # Step 6: normality check
    plot_return_histogram(r)


if __name__ == "__main__":
    main()
