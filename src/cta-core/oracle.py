import classes
import numpy as np

# arm i is dominated if L_j >= L_i and U_j >= U_i for some arm j
# (with at least one strict inequality).


def merge(arr1, arr2):
    m1 = len(arr1)
    m2 = len(arr2)
    arr3 = []

    i = 0
    j = 0

    while i < m1 and j < m2:
        # Sort by decreasing floor L, breaking ties by decreasing ceiling U.
        left = arr1[i]
        right = arr2[j]
        if left[1] > right[1] or (left[1] == right[1] and left[2] >= right[2]):
            arr3.append(left)
            i += 1
        else:
            arr3.append(right)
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
    if n <= 1:
        return arr

    left = merge_sort(arr[: n // 2])
    right = merge_sort(arr[n // 2 :])
    return merge(left, right)


def FindFrontier(old_arms):
    if len(old_arms) == 0:
        return []

    arms = []
    for i in range(len(old_arms)):
        arms.append((i, old_arms[i][0], old_arms[i][1]))

    arms = merge_sort(arms)

    frontier = []
    max_ceiling = float("-inf")

    for arm_id, _floor, ceiling in arms:
        if ceiling > max_ceiling:
            frontier.append(arm_id)
            max_ceiling = ceiling

    # Increasing floor order (decreasing amplitude), as required by the oracle.
    return frontier[::-1]


if __name__ == "__main__":
    test_arms = [(1, 2), (3, 4), (1, 10), (4, 5), (6, 7), (5, 8)]
    print(FindFrontier(test_arms))
