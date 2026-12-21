import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import poisson

# Get the absolute path of the current script
script_path = os.path.abspath(__file__)
# Extract the directory containing the script
script_dir = os.path.dirname(script_path)
# Change the working directory to the script's directory
os.chdir(script_dir)
print("Current Working Directory:", os.getcwd())

df = pd.read_csv("MAA_call_log_Jan-Mar26.csv")
df["call_arrival_timestamp"] = pd.to_datetime(
    df["call_arrival_timestamp"], format="%d/%m/%Y %H:%M"
)
df["mission_end_timestamp"] = pd.to_datetime(
    df["mission_end_timestamp"], format="%d/%m/%Y %H:%M"
)

# what time does the system open and close and how many hours total is it open
OPEN, CLOSE = 9, 17
H = CLOSE - OPEN

# 1. Rate estimate using operating hours only
days = pd.date_range("2026-01-01", "2026-03-31", freq="D")
n, T = len(df), len(days) * H

## FITTING A POISSON PROCESS
# for a (stationary) Poisson process, the maximum likelihood estimator (MLE) of the arrival rate, usually denoted lambda, is n / T,
# and the standard error is sqrt(n) / T
lam = n / T
se = np.sqrt(n) / T

# a 95% CI for lambda is lam ± 1.96 * se
print(
    f"lambda = {lam:.4f}/h  (95% CI {lam - 1.96 * se:.4f}-{lam + 1.96 * se:.4f}), {lam * H:.2f}/day"
)

## GOODNESS OF FIT TEST
# Now let's carry out a Chi-squared goodness of fit test.

## ASIDE ##
# One of the properties of a Poisson process is that the number of arrivals in disjoint time intervals are
# independent and Poisson distributed with mean lambda * t, where t is the length of the interval (here we'll look at hourly bins, so t=1).
# Therefore, what we want to check is that hourly counts are approximately Poisson distributed with mean lambda.
# The Chi-squared goodness of fit test is a statistical test to determine if the observed counts differ from the expected counts.


# first we work out the distribution of observed hourly counts. We do this by grouping the data by day and hour,
# counting the number of arrivals in each hour, and then counting how many hours had 0 arrivals, 1 arrival, 2 arrivals, etc.
slot = df.groupby(
    [df.call_arrival_timestamp.dt.normalize(), df.call_arrival_timestamp.dt.hour]
).size()
idx = pd.MultiIndex.from_product([days, range(OPEN, CLOSE)])
c = slot.reindex(idx, fill_value=0).values

# here obs counts the occurance of each value in c so obs[i] is the number of hours with i arrivals
obs = np.bincount(c)

# now we compute the expected counts under the Poisson distribution with mean lambda = lam
exp = poisson.pmf(np.arange(len(obs)), lam) * len(c)
exp[-1] += len(c) - exp.sum()  # put the tail mass in the last bin
o, e = list(obs), list(exp)
while e[-1] < 5:  # merge bins with expected < 5
    e[-2] += e.pop()
    o[-2] += o.pop()
chi2 = ((np.array(o) - np.array(e)) ** 2 / np.array(e)).sum()
dof = len(o) - 1 - 1  # one estimated parameter
print(f"Chi-square: {chi2:.2f}, df={dof}, p={stats.chi2.sf(chi2, dof):.3f}")
