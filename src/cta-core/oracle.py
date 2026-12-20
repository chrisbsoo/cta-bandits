import classes 
import numpy as np

# arm i is dominated if L_j > L_i and U_j > U_i for some arm j

def merge(arr1, arr2):
    m1 = len(arr1)
    m2 = len(arr2)
    arr3 = []

    i = 0
    j = 0

    while i < m1 and j < m2:
        if arr1[i][1] >= arr2[j][1]:
            arr3.append(arr1[i])
            i += 1
        else:
            arr3.append(arr2[j])
            j += 1
    
    if i == m1:
        for k in range(j, m2):
            arr3.append(arr2[k])
    else:
        for k in range(i, m1):
            arr3.append(arr1[k])

    return arr3

def merge_sort(arr):
    n = len(arr)
    if n == 1:
        return arr

    left = merge_sort(arr[:n//2])
    right = merge_sort(arr[n//2:])
    return merge(left, right)

def FindFrontier(old_arms):
    frontier = []
    arms = []

    for i in range(len(old_arms)):
        arms.append((i, old_arms[i][0], old_arms[i][1]))

    arms = merge_sort(arms)

    frontier.append(arms[0][0])
    anchor = 0

    for i in range(1, len(arms)):
        if arms[i][2] > arms[anchor][2]:
            frontier.append(arms[i][0])
            anchor = i

    return frontier

def calc_oracle(env):
    if env.a >= env.b:
        V = []
        for i in range(env.K):
            v_sum = 0
            for t in range(env.T):
                v_sum += env.means[i]
                env.reward()
            V.append(v_sum)
        return [np.argmax(V)] * env.T
    else:
        frontier = FindFrontier(env.arms)
        
        for i in frontier:
            for t1 in env.T:
                for t2 in env.T:
                    pass

if __name__ == "__main__":
    test_arms = [(1, 2), (3, 4), (1, 10), (4, 5), (6, 7), (5, 8)]
    print(FindFrontier(test_arms))

