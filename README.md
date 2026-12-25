# RDRobust.jl

I use `rdrobust` to estimate the jump at a cutoff. In `RDRobust.jl` I do the same calculation in Julia using the estimators and bandwidth selectors of Calonico, Cattaneo, Farrell, and Titiunik.

Full documentation: **https://xiangao.github.io/RDRobust.jl/dev/**

## What is included

- **`rdrobust`**: Local polynomial RD point estimators with robust bias-corrected confidence intervals.
- **`rdbwselect`**: Data-driven bandwidth selectors for RD designs.
- **`rdplot`**: Data-driven RD plots (returns data frames for plotting).

Suppose we fit a line on each side of the cutoff. We can also fit a quadratic or a higher
order polynomial. By default we use a triangular kernel. We can change it to Epanechnikov or
uniform and choose the bandwidth by MSE or CER. We can adjust for covariates, allow for
clustering and estimate the variance using nearest neighbors. We can do fuzzy RD too.

I compared the estimates, standard errors and bandwidths with those from `rdrobust` 4.0.0 in R. In the examples in `test/` the differences are within 1e-6. We tried sharp and fuzzy RD both with and without covariates. What if one covariate is a linear combination of the local polynomial terms inside the bandwidth? We can’t identify the adjusted jump. In this case `rdrobust` gives a warning.

## Installation

```julia
using Pkg
Pkg.add(path="/path/to/RDRobust.jl")
```

## Quick Start

```julia
using RDRobust
using CSV
using DataFrames

# Load data
df = CSV.read("rdrobust_senate.csv", DataFrame)
y = df.vote
x = df.margin

# RD estimation
results = rdrobust(y, x)

# Bandwidth selection
bw = rdbwselect(y, x)

# RD plot data
plot_data = rdplot(y, x)
```

## References

- Calonico, Cattaneo and Titiunik (2014): [Robust Data-Driven Inference in the Regression-Discontinuity Design](https://rdpackages.github.io/references/Calonico-Cattaneo-Titiunik_2014_Stata.pdf). *Stata Journal* 14(4): 909-946.
- Calonico, Cattaneo and Titiunik (2015): [rdrobust: An R Package for Robust Nonparametric Inference in Regression-Discontinuity Designs](https://rdpackages.github.io/references/Calonico-Cattaneo-Titiunik_2015_R.pdf). *R Journal* 7(1): 38-51.
- Calonico, Cattaneo, Farrell and Titiunik (2017): [rdrobust: Software for Regression Discontinuity Designs](https://rdpackages.github.io/references/Calonico-Cattaneo-Farrell-Titiunik_2017_Stata.pdf). *Stata Journal* 17(2): 372-404.
