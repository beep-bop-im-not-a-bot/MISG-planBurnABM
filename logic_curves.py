import os
import pandas as pd
import numpy as np

MAX_INDIV_AGE = 100
MAX_TSLB = 50

# PARAM_CSV = "./age-probability-table.csv"   # single CSV file with age, unburned, survival_no_fire
PARAM_CSV = "age-probability-table.csv"

if not os.path.exists(PARAM_CSV):
    raise FileNotFoundError(
        f"Could not find '{PARAM_CSV}'. Ensure it exists and has columns: "
        "age, unburned, survival_no_fire (others ignored)."
    )

df = pd.read_csv(PARAM_CSV)

# pick columns we care about
age_vals = np.array(df["age"])
unburned_vals = np.array(df["unburned"])
survival_vals = np.array(df["survival_no_fire"])

# ensure sorted by age (keeps behavior predictable)
order = np.argsort(age_vals)
age_sorted = age_vals[order]
unburned_sorted = unburned_vals[order]
survival_sorted = survival_vals[order]

# survival in NO-FIRE years: P(survive) for seedlings+trees
ages_indiv = np.arange(MAX_INDIV_AGE + 1)

survival_curve = np.interp(
    ages_indiv,
    age_sorted,
    survival_sorted,
)
survival_curve = np.clip(survival_curve, 0.0, 1.0) #Ensure survival chance is between 0 and 1

# FIRE-year burn probability given TSLB
tslb_vals = np.arange(MAX_TSLB + 1)

unburned_curve = np.interp(
    tslb_vals,
    age_sorted,
    unburned_sorted,
)

unburned_curve = np.clip(unburned_curve, 0.0, 1.0) #Ensure burn chance is between 0 and 1
burn_prob_curve = 1.0 - unburned_curve  # P(burn) in a fire year

# ---------------------------------------------------------
# SIMPLE FECUNDITY (since not provided): logistic rise, mild senescence
# ---------------------------------------------------------
fecundity_curve = 10.0 / (1.0 + np.exp(-(ages_indiv - 10.0) / 3.0))
# fecundity_curve *= np.exp(-np.maximum(0, ages_indiv - 40.0) / 60.0)  # optional mild senescence
