"""
Cellular fire–vegetation model (simple + readable)
Author: Melanie Roberts, Shannon Algar and Zachary den Boer with heavy input from 365 Copilot

Zachary has worked through and removed a lot of redundant AI code

Requirements:
- One CSV file: 'age-probability-table' with columns:
    age, unburned, survival_no_fire, [other columns ignored]
  * age is reused for two curves:
      - survival_no_fire(age): plant (seedlings+trees) survival in NO-FIRE years
      - unburned(age=TSLB): cell probability NOT to burn in FIRE years
  * No missing values assumed.
  * If age > max table age, use the last (oldest) value (flat extrapolation).

Outputs:
- model_outputs/figures/*.png (curves + time series)
- model_outputs/animations/spatial_states.gif (3-panel GIF)
"""





# todo Extensions
# loop over multiple simulations with genuine randomness and get summary results
# explore initial conditions - what does clumping do?
# shapleyX sensitivity analysis [maybe after Friday??]
# heat map of initial state!  DONE
# mean seed stock over time WRONG todo
# heat map of total number of burns per cell. DONE

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import animation
from logic_curves import survival_curve, burn_prob_curve, fecundity_curve
from metrics import clump_metric, edge_metric

rng = np.random.default_rng(6)  # rng generator. can be called with seed, or blank to have random seed

# ---------------------------------------------------------
# SIMPLE PARAMETERS (edit as needed)
# ---------------------------------------------------------


H, W = 30, 30   # grid size (1m x 1m cells)
YEARS = 25      # number of years to simulate
FIRE_INTERVAL = 5  # only every Nth year considers burning

fire_schedule = np.arange(FIRE_INTERVAL, YEARS+1, FIRE_INTERVAL) #List of years where a fire will happen. Makes it easier to reconfigure

#Spatial carrying capacity parameters
SIZE_MAX = 1.0     # max size of a mature individual (tree-sized, capped by cell size)
SIZE_R   = 1.2     # logistic growth rate (tune)
AGE_MAT = 4.0      # maturation age of tree to seed producing
SIZE_MID = AGE_MAT/2     #  midpoint of logistic

CELL_MAX_PLANTS = 20
K = 1  # Total size capacity per cell

INIT_TREES_TOTAL = 300  # initial total trees placed randomly
INIT_SEEDLINGS_TOTAL = 500  # initial total seedlings placed randomly

# seedling maturation (personal, per individual; integer >= 1)
SEEDLING_MAT_MEAN = 5.0
SEEDLING_MAT_SD = 1.5

# immediate establishment loss for seedlings arising from burnt-cell seed dispersal
NEW_SEEDLING_MORTALITY_MEAN = 0.3
SEEDLING_MORTALITY_SD = 0.05

def new_seedling_mortality():
    return np.clip(rng.normal(NEW_SEEDLING_MORTALITY_MEAN, SEEDLING_MORTALITY_SD), 0, 1)


# dispersal kernel: 33% retained at source, exponential decay elsewhere
KERNEL_RADIUS = 2  # neighborhood radius (cells)
CENTER_STAY = 0.33  # retained in source cell
KERNEL_DECAY = 3.0  # exponential length scale for off-center

# interpolation ranges
MAX_INDIV_AGE = 100  # build survival curve up to this age (flat beyond CSV max)
MAX_TSLB = 50  # build burn curve up to this TSLB (flat beyond CSV max)

#TODO make all outputs csv file(s)
# output folders
OUT_DIR = "IBMv2_outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")
ANIM_DIR = os.path.join(OUT_DIR, "animations")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ANIM_DIR, exist_ok=True)

# ---------------------------------------------------------
# LOAD THE ONE CSV & BUILD CURVES (simple, direct)
# ---------------------------------------------------------
PARAM_CSV = "./age-probability-table.csv"   # single CSV file with age, unburned, survival_no_fire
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
    left=survival_sorted[0],
    right=survival_sorted[-1],   # flat extrapolation beyond max age
)
survival_curve = np.clip(survival_curve, 0.0, 1.0)

# FIRE-year burn probability given TSLB
tslb_vals = np.arange(MAX_TSLB + 1)
unburned_curve = np.interp(
    tslb_vals,
    age_sorted,
    unburned_sorted,
    left=unburned_sorted[0],
    right=unburned_sorted[-1],   # flat extrapolation beyond max age
)
unburned_curve = np.clip(unburned_curve, 0.0, 1.0)
burn_prob_curve = 1.0 - unburned_curve  # P(burn) in a fire year

# ---------------------------------------------------------
# SIMPLE FECUNDITY (since not provided): logistic rise, mild senescence
# ---------------------------------------------------------
fecundity_curve = 10.0 / (1.0 + np.exp(-(ages_indiv - 10.0) / 3.0))
fecundity_curve *= np.exp(-np.maximum(0, ages_indiv - 40.0) / 60.0)  # optional mild senescence

# ---------------------------------------------------------
# PLOTS OF LOGIC CURVES
# ---------------------------------------------------------
def make_logic_curve_plots():
    plt.figure(figsize=(10, 5))
    plt.plot(survival_curve[:10], label="survival_no_fire (individual age)")
    plt.xlabel("Individual age (years)")
    plt.ylabel("P(survive) in no-fire year")
    plt.title("Survival in no-fire years")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "curve_survival_no_fire.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(burn_prob_curve, color="tab:red", label="P(burn) in fire year")
    plt.xlabel("TSLB (years since last burn)")
    plt.ylabel("P(burn)")
    plt.title("Burn probability vs TSLB (fire years)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "curve_burn_probability.png"), dpi=150)
    plt.close()
make_logic_curve_plots()

# ---------------------------------------------------------
# BUILD DISPERSAL KERNEL (33% retained, exponential elsewhere)
# ---------------------------------------------------------
xs = np.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1)
X, Y = np.meshgrid(xs, xs)
D = np.sqrt(X ** 2 + Y ** 2)

kernel = np.exp(-D / KERNEL_DECAY)
kernel[KERNEL_RADIUS, KERNEL_RADIUS] = 0.0
kernel = kernel / kernel.sum() * (1.0 - CENTER_STAY)
kernel[KERNEL_RADIUS, KERNEL_RADIUS] = CENTER_STAY

def make_kernel_plot():
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(kernel, cmap="viridis")
    plt.colorbar(label="Probability")
    plt.title("Dispersal kernel (33% retained)")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    max_r = int(D.max())
    rad_bins = np.arange(0, max_r + 1)
    rad_means = []
    for r in rad_bins:
        ring = (D >= r - 0.5) & (D < r + 0.5)
        rad_means.append(kernel[ring].mean() if ring.sum() > 0 else 0.0)
    plt.plot(rad_bins, rad_means, marker="o")
    plt.xlabel("Radius (m)")
    plt.ylabel("Mean probability in ring")
    plt.title("Radial decay of dispersal")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "dispersal_kernel.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------
# HELPERS (simple)
# ---------------------------------------------------------
def count_nonneg(arr3d):
    """Counts how many plants there are in a cell"""
    return (arr3d >= 0).sum(axis=2)

def insert_individuals(age_array, count_matrix, init_age=0):
    """Insert up to K individuals per cell at the first free slots"""
    H, W, _ = age_array.shape
    for i in range(H):
        for j in range(W):
            c = int(count_matrix[i, j])
            if c <= 0:
                continue
            free = np.where(age_array[i, j] < 0)[0]
            if free.size == 0:
                continue
            take = min(c, free.size)
            age_array[i, j, free[:take]] = init_age

def insert_seedlings_with_maturation(seed_age_arr, seed_mat_arr, count_matrix,
                                     mean_age, sd_age, init_age=0):
    H, W, _ = seed_age_arr.shape

    for i in range(H):
        for j in range(W):
            c = int(count_matrix[i, j])
            
            free = np.where(seed_age_arr[i, j] < 0)[0]
            c = min(c, free.size)
            if c <= 0:
                continue
            
            seed_age_arr[i, j, free[:c]] = init_age
            mature_age = np.maximum(1, np.round(
                rng.normal(mean_age, sd_age, size=c)
            )).astype(int)
            seed_mat_arr[i, j, free[:c]] = mature_age #TODO ISSUE: The way this is currently implemented I'm 99% sure every time a batch of seeds are added, they all get the same maturation age

def size_from_age(age):
    """Calculates size of plant given its age"""
    age = np.array(age, dtype=float, ndmin=1)
    # print("Age", age, type(age))
    sizes = SIZE_MAX / (1.0 + np.exp(-SIZE_R * (age - SIZE_MID))) #Logistic with ecologically meaningful parameters

    sizes[age<0] = 0 #Set the size of empty plants to be exactly 0 TODO review if it should be < or <=
    return sizes

def cell_occupied_size(tree_age, seedling_age):
    """
    Returns array: sum of individual sizes in each cell (trees + seedlings).
    tree_age, seedling_age are HxWxK arrays with -1 meaning empty slot.
    """
    occ = np.zeros(tree_age.shape[:2], dtype=float)

    alive_t = (tree_age >= 0) #This probably isn't correct given the time indexing of conversion from sapling to tree? Z: I think its fine
    if alive_t.any():
        tree_sizes = np.zeros_like(tree_age, dtype=float)
        tree_sizes[alive_t] = size_from_age(tree_age[alive_t])
        occ += tree_sizes.sum(axis=2)

    alive_s = (seedling_age >= 0)
    if alive_s.any():
        seedling_sizes = np.zeros_like(seedling_age, dtype=float)
        seedling_sizes[alive_s] = size_from_age(seedling_age[alive_s])
        occ += seedling_sizes.sum(axis=2)

    return occ
# ---------------------------------------------------------
# STATE ARRAYS
# ---------------------------------------------------------
seeds = np.zeros((H, W), dtype=int)

# -1 indicates empty slot for individuals
seedling_age = np.full((H, W, CELL_MAX_PLANTS), -1, dtype=int)
seedling_mat = np.full((H, W, CELL_MAX_PLANTS), -1, dtype=int)
tree_age = np.full((H, W, CELL_MAX_PLANTS), -1, dtype=int)



# time since last burn (TSLB)
tslb = rng.integers(0, 6, size=(H, W))
# ---------------------------------------------------------
# INITIAL POPULATION (random placement; respects K for seedlings+trees)
# ---------------------------------------------------------
# Trees
flat_idx = rng.choice(H * W, size=INIT_TREES_TOTAL, replace=True) #For each initial tree, chose a random cell to put it in, each cell has number
tree_counts = np.bincount(flat_idx, minlength=H * W).reshape(H, W) #How many trees did each cell get
tree_counts = np.minimum(tree_counts, CELL_MAX_PLANTS) #Clip any trees over limit
insert_individuals(tree_age, tree_counts, init_age=rng.integers(1, 5, dtype=int))

# Seedlings (respect capacity for seedlings+trees)
free_slots = CELL_MAX_PLANTS - count_nonneg(tree_age)
flat_idx = rng.choice(H * W, size=INIT_SEEDLINGS_TOTAL, replace=True)
seed_counts = np.bincount(flat_idx, minlength=H * W).reshape(H, W)
seed_counts = np.minimum(seed_counts, free_slots)
insert_seedlings_with_maturation(seedling_age, seedling_mat, seed_counts,
                                 SEEDLING_MAT_MEAN, SEEDLING_MAT_SD, init_age=0)


# === NEW: Initial state heat map (3 panels) ===
init_trees = count_nonneg(tree_age)
init_seedlings = count_nonneg(seedling_age)

# per-cell mean age of living (trees + seedlings)
init_mean_age = np.full((H, W), np.nan, dtype=float)
for i in range(H):
    for j in range(W):
        a_t = tree_age[i, j, :]
        a_s = seedling_age[i, j, :]
        living = np.concatenate([a_t[a_t >= 0], a_s[a_s >= 0]])
        if living.size > 0:
            init_mean_age[i, j] = float(living.mean())

def make_initial_state_plots():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    im0 = axes[0].imshow(init_trees, cmap="Greens", vmin=0, vmax=K)
    axes[0].set_title("Initial trees (count)")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(init_seedlings, cmap="YlGn", vmin=0, vmax=K)
    axes[1].set_title("Initial seedlings (count)")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(init_mean_age, cmap="plasma", interpolation="nearest")
    axes[2].set_title("Initial mean age (trees and seedlings)")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "initial_state_3panel.png"), dpi=150)
    plt.close(fig)
make_initial_state_plots()

# ---------------------------------------------------------
# METRICS + FRAMES
# ---------------------------------------------------------
T_series, Sd_series, Se_series = [], [], []
mean_age_series, p5_age_series, p95_age_series = [], [], []
burnt_prop_series = []
avg_tslb_series, p5_tslb_series, p95_tslb_series = [], [], []

frames_trees, frames_seedlings, frames_seeds = [], [], []

burn_history = []
clump_metrics = []


    

# ---------------------------------------------------------
# SIMULATION
# ---------------------------------------------------------
# === NEW (heatmap accumulation): per-cell running mean of mean age across years ===
age_mean_sum = np.zeros((H, W), dtype=float)  # sum of per-year mean ages per cell
age_mean_count = np.zeros((H, W), dtype=int)  # number of years with at least 1 living indiv in cell
seeds_mean_series, seeds_p5_series, seeds_p95_series = [], [], []  # seed stock statistics series

for year in range(1, YEARS + 1):
    fire_year = year in fire_schedule #True if year is in fire schedule else False
    if year % 10 == 0:
        print(f"Simulating year {year}")

    # Determine burns (only on fire years)
    if fire_year:
        tslb_clipped = np.clip(tslb, 0, MAX_TSLB)
        p_burn = burn_prob_curve[tslb_clipped] #HxW of burn chance of each cell
        burns = (rng.random((H, W)) < p_burn) #Randomly assign what cells get burned based on fuel load
        burn_history.append(burns.astype(int))#Store map of cells burnt this cycle
    else:
        burns = np.zeros((H, W), dtype=bool)

    # NO-FIRE survival for all living individuals (applies every year; burnt cells fixed later)
    for arr in (seedling_age, tree_age):
        alive = (arr >= 0)
        if alive.any():
            ages = np.clip(arr[alive], 0, MAX_INDIV_AGE)  # Use alive mask to get ages of alive plants, clipped to ensure doesn't exceed max
            survive = (rng.random(ages.shape) < survival_curve[ages])  # Get boolean mask for natural deaths
            new_vals = np.where(survive, ages + 1, -1)  # If tree survived, ages by 1, else dies: set to -1
            arr[alive] = new_vals



    # Seedlings maturing into trees aka recruitment
    for i in range(H):
        for j in range(W):
            idx = np.where((seedling_age[i, j] >= 0) & (seedling_age[i, j] >= seedling_mat[i, j]))[0]
            if idx.size == 0:
                continue
            free = np.where(tree_age[i, j] < 0)[0]
            if free.size == 0:
                continue
            take = min(idx.size, free.size)
            tree_age[i, j, free[:take]] = seedling_mat[i, j, idx[:take]]  # tree age = maturation age
            seedling_age[i, j, idx[:take]] = -1
            seedling_mat[i, j, idx[:take]] = -1

    # FIRE EFFECTS
    if fire_year and burns.any():
        # Kill all seedlings and trees in burnt cells
        tree_age[burns] = -1
        seedling_age[burns] = -1
        seedling_mat[burns] = -1

        # Disperse ALL seeds from burnt cells into seedlings according to kernel (wrap-around)
        # AFAIK We decided no wrap around was better. TODO fix this
        new_seedlings_counts = np.zeros_like(seeds)
        


        for (i, j) in zip(*np.where(burns)):
            s = int(seeds[i, j])
            if s <= 0:
                continue
            flat_kernel = kernel.flatten()
            draw = rng.multinomial(s, flat_kernel).reshape((2*KERNEL_RADIUS+1,2*KERNEL_RADIUS+1)) # 'Rolls' kernel as many times as seeds and counts resultant seeds in cells of kernel
            left = max(0, j - KERNEL_RADIUS)
            right = min(W, j + KERNEL_RADIUS + 1)
            up = max(0, i - KERNEL_RADIUS)
            down = min(H, i + KERNEL_RADIUS + 1)
            kl = left-j+KERNEL_RADIUS
            kr = right-j+KERNEL_RADIUS
            ku = up-i+KERNEL_RADIUS
            kd = down-i+KERNEL_RADIUS
            new_seedlings_counts[left:right, up:down] += draw[kl:kr, ku:kd]

            # idx = 0
            # for dy in range(-KERNEL_RADIUS, KERNEL_RADIUS + 1):
            #     ni = (i + dy) % H
            #     for dx in range(-KERNEL_RADIUS, KERNEL_RADIUS + 1):
                    
            #         nj = (j + dx) % W
            #         new_seedlings_counts[ni, nj] += draw[idx]
            #         idx += 1

        # Establishment mortality for NEW seedlings
        survive_prob = 1.0 - new_seedling_mortality()
        new_seedlings_counts = rng.binomial(new_seedlings_counts, survive_prob)

        
        
        # ------------New carrying capacity code-----------------------------
        # Capacity based on occupied "size" rather than counts
        occ_size = cell_occupied_size(tree_age, seedling_age)          # HxW
        # print("occ_size",occ_size)
        free_size = np.maximum(0, K - occ_size)                 # HxW


         # each NEW seedling starts at age 0, so it has a fixed initial size
        s0 = size_from_age(0)[0] #This is Shannon's code. In discussion Thursday afternoon without her, it was decided this should be 0. Personally, I like this better. TODO review this
        #Evaluates currently to 0.0831727. If changed, will have to fix div by 0 below
        print("s0",s0)
        # limit by remaining size budget
        max_add_by_size = np.floor(free_size / s0).astype(int)
        # print("max",max_add_by_size)

        new_seedlings_counts = np.minimum(new_seedlings_counts, max_add_by_size)

        # Capacity (trees + seedlings <= K)
        trees_now = count_nonneg(tree_age)
        seedlings_now = count_nonneg(seedling_age)
        free = np.maximum(0, CELL_MAX_PLANTS - trees_now - seedlings_now)
        free = np.minimum(free, max_add_by_size)
        add = np.minimum(new_seedlings_counts, free)

        # Insert new seedlings (age=0) and assign personal maturation ages
        insert_seedlings_with_maturation(seedling_age, seedling_mat, add,
                                         SEEDLING_MAT_MEAN, SEEDLING_MAT_SD, init_age=0)
        # ---------------------------------------------------------------------------------------------

        
        # Burnt-cell seeds are consumed (converted), so reset to 0
        seeds[burns] = 0

    # SEED PRODUCTION (AFTER burnt handling)
    alive_trees = (tree_age >= 0)
    if alive_trees.any():
        ages = np.clip(tree_age[alive_trees], 0, MAX_INDIV_AGE)
        expected = fecundity_curve[ages]
        temp = np.zeros_like(tree_age, dtype=float)
        temp[alive_trees] = expected
        produced = rng.poisson(temp.sum(axis=2))
    else:
        produced = np.zeros((H, W), dtype=int)

    if fire_year:
        produced[burns] = 0
    seeds += produced

    # Final maturation pass (some brand-new seedlings won’t mature immediately, but included for completeness)
    for i in range(H):
        for j in range(W):
            idx = np.where((seedling_age[i, j] >= 0) & (seedling_age[i, j] >= seedling_mat[i, j]))[0]
            if idx.size == 0:
                continue
            free = np.where(tree_age[i, j] < 0)[0]
            if free.size == 0:
                continue
            take = min(idx.size, free.size)
            tree_age[i, j, free[:take]] = seedling_mat[i, j, idx[:take]]
            seedling_age[i, j, idx[:take]] = -1
            seedling_mat[i, j, idx[:take]] = -1

    # Update TSLB
    tslb[burns] = 0
    tslb[~burns] += 1

    # Metrics
    T_series.append(int(count_nonneg(tree_age).sum()))
    Sd_series.append(int(count_nonneg(seedling_age).sum()))
    Se_series.append(int(seeds.sum()))

    ages_combined = np.concatenate([
        tree_age[tree_age >= 0],
        seedling_age[seedling_age >= 0]
    ])
    if ages_combined.size:
        mean_age_series.append(float(np.mean(ages_combined)))
        p5_age_series.append(float(np.percentile(ages_combined, 5)))
        p95_age_series.append(float(np.percentile(ages_combined, 95)))
    else:
        mean_age_series.append(np.nan)
        p5_age_series.append(np.nan)
        p95_age_series.append(np.nan)

    burnt_prop_series.append(float(burns.mean()) if fire_year else np.nan)
    avg_tslb_series.append(float(np.mean(tslb)))
    p5_tslb_series.append(float(np.percentile(tslb, 5)))
    p95_tslb_series.append(float(np.percentile(tslb, 95)))

    # === NEW (heatmap accumulation inside loop) ===
    # For each cell, compute the mean age of (trees + seedlings) alive this year; accumulate over time.
    for i in range(H):
        for j in range(W):
            a_t = tree_age[i, j, :]
            a_s = seedling_age[i, j, :]
            living = np.concatenate([a_t[a_t >= 0], a_s[a_s >= 0]])
            if living.size > 0:
                age_mean_sum[i, j] += float(living.mean())
                age_mean_count[i, j] += 1
    # === NEW: per-year seed stock statistics across cells ===
    flat_seeds = seeds.ravel().astype(float)
    seeds_mean_series.append(float(flat_seeds.mean()))
    seeds_p5_series.append(float(np.percentile(flat_seeds, 5)))
    seeds_p95_series.append(float(np.percentile(flat_seeds, 95)))

    # frames for animation
    frames_trees.append(count_nonneg(tree_age))
    frames_seedlings.append(count_nonneg(seedling_age))
    frames_seeds.append(seeds.copy())

    #Save clump metric
    tree_counts = count_nonneg(tree_age)
    clump_metrics.append(clump_metric(tree_counts))


# ---------------------------------------------------------
# TIME SERIES PLOTS
# ---------------------------------------------------------
years_axis = np.arange(1, YEARS + 1)

def make_time_series_plots():
    plt.figure(figsize=(10, 6))
    plt.plot(years_axis, T_series, label="Trees")
    plt.plot(years_axis, Sd_series, label="Seedlings")
    plt.plot(years_axis, Se_series, label="Seeds")
    plt.xlabel("Year")
    plt.ylabel("Total")
    plt.title("Time series of Trees, Seedlings, Seeds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "time_series_populations.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    mean_arr = np.array(mean_age_series)
    p5_arr = np.array(p5_age_series)
    p95_arr = np.array(p95_age_series)
    plt.plot(years_axis, mean_arr, color="k", label="Mean age (trees+seedlings)")
    plt.fill_between(years_axis, p5_arr, p95_arr, color="gray", alpha=0.3, label="5%–95%")
    plt.xlabel("Year")
    plt.ylabel("Age (years)")
    plt.title("Age statistics over time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "time_series_age_stats.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    vals = np.array(burnt_prop_series, dtype=float)
    plt.plot(years_axis, vals, marker="o", linestyle="-", color="tab:red")
    plt.xlabel("Year")
    plt.ylabel("Proportion of cells burnt")
    plt.title("Proportion burnt (fire years only)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "time_series_burnt_fraction.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    avg_arr = np.array(avg_tslb_series)
    p5_t = np.array(p5_tslb_series)
    p95_t = np.array(p95_tslb_series)
    plt.plot(years_axis, avg_arr, color="tab:blue", label="Mean TSLB")
    plt.fill_between(years_axis, p5_t, p95_t, color="tab:blue", alpha=0.2, label="5%–95%")
    plt.xlabel("Year")
    plt.ylabel("TSLB (years)")
    plt.title("TSLB statistics over time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "time_series_TSLB.png"), dpi=150)
    plt.close()

    # === Edge metric of fires over time ===|
    burn_edge_metrics = []
    rand_edge_metrics=[]

    for burn in burn_history:
        burn_edge_metrics.append(edge_metric(burn))
        rand_perm = rng.permutation(burn)
        rand_edge_metrics.append(edge_metric(rand_perm))


        
    plt.plot(burn_edge_metrics)
    plt.plot(rand_edge_metrics)
    plt.xlabel("Burn number")
    plt.ylabel("Edge metric")
    plt.title(f"Edge metric for burns and random permutation. Interval:{FIRE_INTERVAL}")
    plt.legend(["Burn metric", "Random permutation metric"])
    plt.savefig(os.path.join(FIG_DIR, f"burns_edge_metric_interval{FIRE_INTERVAL}.png"), dpi=150)
    plt.close()
    # ---------------------------------------
        
    # === Clump metric of fires over time ===|
    plt.plot(clump_metrics)

    plt.xlabel("Year number")
    plt.ylabel("Clump metric")
    plt.title(f"Clump metric for trees. Interval:{FIRE_INTERVAL}")
    plt.savefig(os.path.join(FIG_DIR, f"tree_clump_metric_interval{FIRE_INTERVAL}.png"), dpi=150)
    plt.close()
    # ---------------------------------------

    # === NEW: time series of mean seed stock with 5–95% band ===
    # mean seed stock is mean seeds per cell each year ...
    plt.figure(figsize=(10, 6))
    plt.plot(years_axis, seeds_mean_series, color="tab:purple", label="Mean seeds per cell")
    plt.fill_between(years_axis, seeds_p5_series, seeds_p95_series,
                    color="tab:purple", alpha=0.2, label="5%–95% across cells")
    plt.xlabel("Year")
    plt.ylabel("Seeds per cell")
    plt.title("Mean seed stock over time (per cell) with 5–95% band")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "time_series_seed_stock_mean_p5p95.png"), dpi=150)
    plt.close()

    # === NEW: three-panel time series (separate subplots) ===
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(years_axis, T_series, color="forestgreen")
    axes[0].set_ylabel("Trees (total)")
    axes[0].set_title("Trees over time")

    axes[1].plot(years_axis, Sd_series, color="olivedrab")
    axes[1].set_ylabel("Seedlings (total)")
    axes[1].set_title("Seedlings over time")

    axes[2].plot(years_axis, Se_series, color="tab:purple")
    axes[2].set_ylabel("Seeds (total)")
    axes[2].set_xlabel("Year")
    axes[2].set_title("Seeds over time")

    # optional: faint markers for fire years
    for ax in axes:
        for y in years_axis:
            if y % FIRE_INTERVAL == 0:
                ax.axvline(y, color="k", alpha=0.06, linewidth=1)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "time_series_3panel.png"), dpi=150)
    plt.close(fig)

    # === NEW: heatmap of per-cell mean age across all time ===
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_age_time = age_mean_sum / np.maximum(1, age_mean_count)

    # Cells that never hosted living individuals across all years -> set to NaN for clarity
    mean_age_time[age_mean_count == 0] = np.nan

    plt.figure(figsize=(7, 6))
    im = plt.imshow(mean_age_time, cmap="plasma", interpolation="nearest")
    cbar = plt.colorbar(im, label="Mean age across time (years)")
    plt.title("Per-cell mean age (trees + seedlings) averaged across years")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "heatmap_mean_age_across_time.png"), dpi=150)
    plt.close()


    # === NEW: heat map of total burns per cell across the simulation ===
    burn_count = np.array(burn_history).sum(0)

    plt.figure(figsize=(7, 6))
    im = plt.imshow(burn_count, cmap="Reds", interpolation="nearest")
    plt.title("Total burns per cell across simulation")
    plt.axis("off")
    cbar = plt.colorbar(im, label="Burn count")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "heatmap_total_burns.png"), dpi=150)
    plt.close()

make_time_series_plots()


# ---------------------------------------------------------
# 3-PANEL ANIMATION (Seeds, Seedlings, Trees)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
ax_se, ax_sd, ax_t = axes

im_se = ax_se.imshow(frames_seeds[0], cmap="magma", vmin=0, vmax=max(1, np.max(frames_seeds) // 3))
ax_se.set_title("Seeds")
ax_se.axis("off")

im_sd = ax_sd.imshow(frames_seedlings[0], cmap="YlGn", vmin=0, vmax=K)
ax_sd.set_title("Seedlings")
ax_sd.axis("off")

im_t = ax_t.imshow(frames_trees[0], cmap="Greens", vmin=0, vmax=K)
ax_t.set_title("Trees")
ax_t.axis("off")

fig.tight_layout()
fig.colorbar(im_se, ax=ax_se, fraction=0.046, pad=0.04)
fig.colorbar(im_sd, ax=ax_sd, fraction=0.046, pad=0.04)
fig.colorbar(im_t, ax=ax_t, fraction=0.046, pad=0.04)


def init():
    im_se.set_data(frames_seeds[0])
    im_sd.set_data(frames_seedlings[0])
    im_t.set_data(frames_trees[0])
    return [im_se, im_sd, im_t]


def animate(k):
    im_se.set_data(frames_seeds[k])
    im_sd.set_data(frames_seedlings[k])
    im_t.set_data(frames_trees[k])
    ax_se.set_title(f"Seeds (Year {k + 1})")
    ax_sd.set_title(f"Seedlings (Year {k + 1})")
    ax_t.set_title(f"Trees (Year {k + 1})")
    return [im_se, im_sd, im_t]

def make_animation():
    anim = animation.FuncAnimation(fig, animate, init_func=init, frames=YEARS, interval=200, blit=False)
    gif_path = os.path.join(ANIM_DIR, "spatial_states.gif")
    try:
        anim.save(gif_path, writer=animation.PillowWriter(fps=5))
    except Exception as e:
        print("Animation not saved:", e)
    plt.close(fig)
    print("Animation:", gif_path)

# make_animation()
print("Figures:", FIG_DIR)

print("Done!")
