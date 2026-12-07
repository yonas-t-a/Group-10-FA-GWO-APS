"""Karimi et al. Loan SCM, NeurIPS 2020 Appendix E.1.2, equations E.11–18."""

import numpy as np
import pandas as pd
from scipy.special import expit

NAMES = (
    "gender",
    "age",
    "education",
    "loan_amount",
    "loan_duration",
    "income",
    "savings",
)
ACTIONABLE = ("education", "loan_amount", "income", "savings")
PARENTS = ((), (), (0, 1), (0, 1), (0, 1, 3), (0, 1, 2), (5,))
EQUATIONS = (
    "u1",
    "u2-35",
    "sigmoid(-1+.5*G+sigmoid(.1*A)+u3)-.5",
    "1-.01*(A-5)^2+G+u4",
    "-1+.1*A+2*G+L+u5",
    "-4+.1*(A+35)+2*G+G*E+u6",
    "-4+1.5*max(I,0)+u7",
)
NOISE = (
    "Bernoulli(.5)",
    "Gamma(shape=10,scale=3.5)",
    "Normal(0,sd=.5)",
    "Normal(0,sd=2)",
    "Normal(0,sd=3)",
    "Normal(0,sd=2)",
    "Normal(0,sd=5)",
)


def probability(x):
    l, d, i, s = (x[n] for n in NAMES[3:])
    return expit(0.3 * (-l - d + i + s + i * s))


def rollout(noise, actions=None):
    actions = actions or {}
    if set(actions) - set(ACTIONABLE):
        raise ValueError(
            "Only education, loan_amount, income and savings permit direct intervention"
        )
    if any(not np.isscalar(v) or not np.isfinite(v) for v in actions.values()):
        raise ValueError("Actions require finite scalar assignments")
    if "education" in actions and not -0.5 < actions["education"] < 0.5:
        raise ValueError("Education is continuous in (-.5,.5)")
    g = noise["u1"]
    a = noise["u2"] - 35
    e = actions.get(
        "education", expit(-1 + 0.5 * g + expit(0.1 * a) + noise["u3"]) - 0.5
    )
    l = actions.get("loan_amount", 1 - 0.01 * (a - 5) ** 2 + g + noise["u4"])
    d = -1 + 0.1 * a + 2 * g + l + noise["u5"]
    i = actions.get("income", -4 + 0.1 * (a + 35) + 2 * g + g * e + noise["u6"])
    s = actions.get("savings", -4 + 1.5 * np.maximum(i, 0) + noise["u7"])
    return dict(zip(NAMES, (g, a, e, l, d, i, s)))


def generate(n=2000, seed=42):
    rng = np.random.RandomState(seed)
    draws = [rng.binomial(1, 0.5, n), rng.gamma(10, 3.5, n)]
    draws.extend(rng.normal(0, sd, n) for sd in (0.5, 2, 3, 2, 5))
    u = pd.DataFrame(dict(zip([f"u{i}" for i in range(1, 8)], draws)))
    u["u_target"] = rng.uniform(size=n)
    x = pd.DataFrame(rollout(u))
    x["target"] = (u.u_target < probability(x)).astype(int)
    ids = [f"loan-{i+1}" for i in range(n)]
    for frame in (x, u):
        frame.insert(0, "instance_id", ids)
    return x, u
