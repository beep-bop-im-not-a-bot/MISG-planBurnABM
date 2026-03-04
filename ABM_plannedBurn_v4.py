"""
Cellular fire–vegetation model (simple + readable)
Author: Melanie Roberts, Shannon Algar and Zachary den Boer with input from 365 Copilot

Requirements:
- One CSV file: 'age-probability-table' with columns:
    age, unburned, survival_no_fire, [other columns ignored]
  * age is reused for two curves:
      - survival_no_fire(age): plant (seedlings+trees) survival in NO-FIRE years
      - unburned(age=TSLB): cell probability NOT to burn in FIRE years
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
from metrics import *

rng = np.random.default_rng()  # rng generator. can be called with seed, or blank to have random seed

def new_seedling_mortality(SEEDLING_MORTALITY_MEAN, SEEDLING_MORTALITY_SD):
    return np.clip(rng.normal(SEEDLING_MORTALITY_MEAN, SEEDLING_MORTALITY_SD), 0, 1)



def run_sim(
        H, W, YEARS, fire_schedule, INIT_TREES_TOTAL,INIT_SEEDLINGS_TOTAL, SIZE_MAX=1, SIZE_R=1.2, CELL_MAX_PLANTS=8, K=1,
            SEEDLING_MAT_MEAN = 5.0, SEEDLING_MAT_SD = 1.5, SEEDLING_MORTALITY_MEAN = 0.3, SEEDLING_MORTALITY_SD = 0.05,
            KERNEL_RADIUS = 2, CENTER_STAY = 0.33, KERNEL_DECAY = 3.0, OUT_DIR = None
):
    """
    H,W: Dimensions of simulation grid
    YEARS: Number of years to simulate
    fire_schedule: List of years to do a burn. If given int n, will generate regular schedule of every n years

    INIT_TREES_TOTAL: initial total trees placed randomly
    INIT_SEEDLINGS_TOTAL: initial total seedlings placed randomly

    SIZE_MAX: Maximum size of mature plant
    SIZE_R: Growth rate
    CELL_MAX_PLANTS: Artifical cap on how many plants can be in a cell
    K: Size capacity of each cell

    SEEDLING_MAT_MEAN, ..._SD: Mean and standard deviation of plant maturation age
    SEEDLING_MORTALITY_MEAN, ..._SD: Mean and standard deviation of immediate mortality of seed turning into seedling

    KERNEL_RADIUS = 2  # neighborhood radius (cells) for seed dispersal kerned
    CENTER_STAY = 0.33  # % seeds retained in source cell
    KERNEL_DECAY = 3.0  # exponential length scale for off-center seed distribution kernel

    OUT_DIR: File name to save histories in. If left blank, histories will not be saved    
    """
    if isinstance(fire_schedule, int):
        fire_schedule = np.arange(fire_schedule, YEARS+1, fire_schedule)
    try:
        fire_schedule = np.array(fire_schedule, dtype=int)
    except:
        raise Exception("Fire_schedule must be int or array-like of ints. Given", type(fire_schedule),fire_schedule)
    
    SIZE_MID = SEEDLING_MAT_MEAN/2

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

    # interpolation ranges
    MAX_INDIV_AGE = 100  # build survival curve up to this age (flat beyond CSV max)
    MAX_TSLB = 50  # build burn curve up to this TSLB (flat beyond CSV max)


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
                seed_mat_arr[i, j, free[:c]] = mature_age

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

    # ---------------------------------------------------------
    # METRICS
    # ---------------------------------------------------------

    burn_history = []
    seed_history = []
    seedling_history = []
    tree_history = []

    clump_metrics = []



    # ---------------------------------------------------------
    # SIMULATION
    # ---------------------------------------------------------
    def do_year_step(year):
        nonlocal seeds, tslb
        #Save history
        seed_history.append(seeds.copy())
        seedling_history.append(seedling_age.copy())
        tree_history.append(tree_age.copy())
        #Save clump metric
        tree_counts = count_nonneg(tree_age)
        clump_metrics.append(clump_metric(tree_counts))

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

                # Cull youngest seedling if insufficient space
                occ_size = cell_occupied_size(tree_age, seedling_age)    
                k = 0
                while occ_size[i,j] > K:
                    # print("trying to cull!",k, "Occ_size", round(occ_size[i,j],2))
                    k += 1
                    if k > CELL_MAX_PLANTS:
                        # print("Failed to cull!")
                        # print(seedling_age[i,j])
                        # print("------------------------")
                        # If failed, no seedlings, would need to cull trees. better solution probably to stunt growth
                        break
                    seedling_age[i, j, CELL_MAX_PLANTS-k] = -1
                    occ_size = cell_occupied_size(tree_age, seedling_age)   

        # FIRE EFFECTS
        if fire_year and burns.any():
            # Kill all seedlings and trees in burnt cells
            tree_age[burns] = -1
            seedling_age[burns] = -1
            seedling_mat[burns] = -1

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
            survive_prob = 1.0 - new_seedling_mortality(SEEDLING_MORTALITY_MEAN, SEEDLING_MORTALITY_SD)
            new_seedlings_counts = rng.binomial(new_seedlings_counts, survive_prob)

            
            
            # ------------New carrying capacity code-----------------------------
            # Capacity based on occupied "size" rather than counts
            occ_size = cell_occupied_size(tree_age, seedling_age)          # HxW
            # print("occ_size",occ_size)
            free_size = np.maximum(0, K - occ_size)                 # HxW


            # each NEW seedling starts at age 0, so it has a fixed initial size
            s0 = size_from_age(0)[0] #This is Shannon's code. In discussion Thursday afternoon without her, it was decided this should be 0. Personally, I like this better. TODO review this
            #Evaluates currently to 0.0831727. If changed, will have to fix div by 0 below
            # limit by remaining size budget
            max_add_by_size = np.floor(free_size / s0).astype(int)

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


    for year in range(1, YEARS + 1):
        do_year_step(year)

    print(last_int_plant_pop_avg(fire_schedule,seedling_history,tree_history))

    print("Done!")
