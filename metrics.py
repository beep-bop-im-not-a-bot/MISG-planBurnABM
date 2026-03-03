import numpy as np

def edge_metric(mask:np.ndarray)->float:
    """Takes 2d array and counts number of edges with True on one side and False on the other. Edges on border are not counted. Normalised by max: 4* min(trues, falses)"""
    if mask.dtype==bool:
        mask = mask.astype(int)
    elif not(np.all((mask.flatten()==1) | (mask.flatten()==0))):
        print("WARNING! Input to edge metric is not array of bool or 1s and 0s. Results may be nonsense, you probably did something wrong. That's ok :)")
            
    count = 0
    h,w = mask.shape
    n_trues = mask.sum()
    n_falses = h*w-mask.sum()
    max = 4*np.min((n_trues,n_falses))
    if max == 0:
        return 0
        
    up = np.roll(mask,-1,0)
    up[-1,:] = -1
    down = np.roll(mask,1,0)
    down[0,:] = -1
    left = np.roll(mask,-1,1)
    left[:,-1] = -1
    right = np.roll(mask,1,1)
    right[:,0] = -1
    for shifted in (up,down,left,right):
        overlay = shifted + mask
        count += overlay.sum(where= overlay==1) #Counts all 1s, corresponding to when a true gets overlaid with false or vice versa.
        #False on False makes 0+0, True on True 1+1. Boundary on False is -1+0, Boundary on True is -1+1
    count/=2 #Remove double count
    return count/max

def clump_metric(mask:np.ndarray)->float:
    """Takes 2d array, sums the products of each cell with each of its neighbours. Edges on border are 0. Normalised by sum**2/2"""
    if mask.dtype==bool:
        mask = mask.astype(int)
    count = 0

    max = mask.sum()**2/2
    if max == 0:
        return 0

    up = np.roll(mask,-1,0)
    up[-1,:] = 0
    down = np.roll(mask,1,0)
    down[0,:] = 0
    left = np.roll(mask,-1,1)
    left[:,-1] = 0
    right = np.roll(mask,1,1)
    right[:,0] = 0
    for shifted in (up,down,left,right):
        overlay = shifted * mask
        count += overlay.sum()

    return count/max

def last_int_seedling_pop_avg(fire_schedule, seedling_history):
    """Run at end of simulation to get average seedling population between last two burns"""
    span = fire_schedule[-2:]

    n_seedlings = (np.asarray(seedling_history)[span[0]:span[1]]>=0).sum(axis=(1,2,3))
    return np.mean(n_seedlings)

def last_int_tree_pop_avg(fire_schedule, tree_history):
    """Run at end of simulation to get average tree population between last two burns"""
    span = fire_schedule[-2:]
    n_trees = (np.asarray(tree_history)[span[0]:span[1]]>=0).sum(axis=(1,2,3))

    return np.mean(n_trees)

def last_int_plant_pop_avg(fire_schedule, seedling_history, tree_history):
    """Run at end of simulation to get average plant population between last two burns"""


    return last_int_seedling_pop_avg(fire_schedule, seedling_history) + last_int_tree_pop_avg(fire_schedule,tree_history)



def global_seedling_pop_avg(fire_schedule, seedling_history):
    """Run at end of simulation to get average seedling population over simulation"""


    n_seedlings = (np.asarray(seedling_history)>=0).sum(axis=(1,2,3))
    return np.mean(n_seedlings)

def global_tree_pop_avg(fire_schedule, tree_history):
    """Run at end of simulation to get average tree population over simulation"""

    n_trees = (np.asarray(tree_history)>=0).sum(axis=(1,2,3))

    return np.mean(n_trees)

def global_plant_pop_avg(fire_schedule, seedling_history, tree_history):
    """Run at end of simulation to get average plant population over simulation"""


    return global_seedling_pop_avg(fire_schedule, seedling_history) + global_tree_pop_avg(fire_schedule,tree_history)