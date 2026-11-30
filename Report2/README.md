# Math 551 Report 2: Modeling MSFT with Geometric Brownian Motion

This repository contains the code and data for Report 2 in Math 551. It estimates the drift ($\mu$) and volatility ($\sigma$) of Microsoft's stock price under a Geometric Brownian Motion (GBM) model and checks the fit by simulation.

## Model

$$
S(t) = S(0)\, e^{\left(\mu - \frac{\sigma^2}{2}\right)t + \sigma W(t)}
$$

Daily log returns $r_i = \ln(S_i / S_{i-1})$ are then i.i.d. normal with mean $(\mu - \sigma^2/2)/252$ and variance $\sigma^2/252$. Matching these to the sample mean $\bar r$ and sample standard deviation $s_r$ (method of moments) gives

$$
\hat\sigma = s_r\sqrt{252}, \qquad \hat\mu = 252\,\bar r + \frac{\hat\sigma^2}{2}.
$$

## Files

| File | Description |
|---|---|
| `msft_gbm_model.py` | Loads the data, computes log returns, estimates $\mu$ and $\sigma$, simulates GBM paths, and makes the plots |
| `msft.csv` | Daily MSFT closing prices, 10/26/2016 to 10/23/2026 (2,512 trading days) |
| `requirements.txt` | Python packages needed |

## How to run

```bash
pip install -r requirements.txt
python msft_gbm_model.py
```

The script reads the data file named in `FILE_NAME` at the top of `msft_gbm_model.py`. Make sure it matches the CSV file name exactly (on Linux, file names are case-sensitive).

## Output

The script prints the parameter estimates and opens these plots:

1. Simulated GBM paths with the estimated $\hat\mu$ and $\hat\sigma$, compared with the actual MSFT price
2. Two contrast plots with $\sigma$ halved and doubled, showing fluctuations that are too small and too large
3. A histogram of daily log returns against the normal curve GBM predicts

## Results

| Quantity | Value |
|---|---|
| Mean daily log return, $\bar r$ | 0.000907 |
| Std. dev. of daily log returns, $s_r$ | 0.017460 |
| Annualized volatility, $\hat\sigma$ | 0.2772 (27.7% per year) |
| Annualized drift, $\hat\mu$ | 0.2669 (26.7% per year) |
| Approx. standard error of $\hat\mu$ | 0.0878 |

The volatility estimate is precise, but the drift is only known to within roughly ±18 percentage points, since ten years of data is not much for estimating a mean growth rate. Simulations use a fixed random seed (42), so results are reproducible.
