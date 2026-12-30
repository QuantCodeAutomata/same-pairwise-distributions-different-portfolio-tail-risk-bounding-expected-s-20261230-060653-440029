"""Values reported in the paper, used only for comparison."""

# Table 1: (q, theta) -> (k, h).
TABLE1 = {
    ("0.05", "-2/3"): (3233283040905, 0.5915953800),
    ("0.05", "-0.406502"): (3272500601292, 0.5999999946),
    ("0.05", "-0.406501"): (3272500753652, 0.6000000264),
    ("0.05", "0"): (3335341746741, 0.6125820571),
    ("0.05", "2/3"): (3441336258905, 0.6317438999),
    ("0.01", "-2/3"): (4338868952552, 0.7259756436),
    ("0.01", "2/3"): (4644473999673, 0.7719920981),
}
# Section 6.2: theta_lim enclosure, P(all desks lose) and family range in millions.
THETA_LIM_INTERVAL = (-0.406502, -0.406501)
ALL_LOSE_PROBABILITY_PCT = 12.037
RANGE_MILLIONS = (5.916, 6.317)
# Section 6.2: stated lower bound of H(2/3) - H(-2/3) at q = 0.05.
MINIMUM_FAMILY_GAP = 0.04014

# Table 2, by tail mass.
TABLE2 = {
    "0.05": {
        "v1": 0.029273, "v2": 0.058390, "v3": 0.102968, "v3_share": 0.281365,
        "critical_price": 0.31954, "optimal_share": 0.23111, "ratio_3_13": 0.93660,
    },
    "0.01": {
        "v1": 0.024521, "v2": 0.104545, "v3": 0.404593, "v3_share": 0.510984,
        "critical_price": 0.19397, "optimal_share": 0.0, "ratio_3_13": 1.06796,
    },
}

# Table 3: (budget, q) -> MSE x 1e6 (complete, mixed), ratio, paired standard error.
TABLE3 = {
    (1300, "0.05"): (287.0, 262.0, 0.911, 0.014),
    (1300, "0.01"): (621.0, 670.0, 1.079, 0.016),
    (5200, "0.05"): (70.4, 66.6, 0.946, 0.014),
    (5200, "0.01"): (152.0, 162.0, 1.063, 0.015),
}
# Section 6.4: shortfalls at independence and root-mean-square errors in dollars.
TARGETS = {"0.05": 0.6125820571, "0.01": 0.7520715522}
RMSE_DOLLARS_1300 = {
    "0.05": {"complete": 170_000, "mixed": 162_000},
    "0.01": {"complete": 249_000, "mixed": 259_000},
}

# Table 4: (theta, budget) -> complete %, mixed %, difference (points), paired SE.
TABLE4 = {
    ("-0.5", 1300): (40.1, 39.6, -0.54, 0.53),
    ("-0.5", 5200): (34.6, 34.3, -0.29, 0.53),
    ("-0.3", 1300): (43.6, 44.4, 0.76, 0.55),
    ("-0.3", 5200): (35.6, 35.2, -0.39, 0.52),
}

# Proposition 6.2, by tail mass: largest ratio, smallest ratio, break-even price.
PROPOSITION62 = {
    "0.05": (1.01066, 0.89286, 0.19086),
    "0.01": (1.16145, 1.03306, 0.07953),
}
CROSSING_INTERVAL = (-0.5906360, -0.5906359)
# Table 5: theta -> (95% CVaR in millions, limiting MSE ratio).
TABLE5 = {
    "-2/3": (5.916, 1.011),
    "-1/2": (5.970, 0.988),
    "-3/10": (6.034, 0.965),
    "0": (6.126, 0.937),
    "2/3": (6.317, 0.893),
}
