import numba
from numba import prange, typed
import numpy as np
import time


@numba.njit
def rankdata(a: np.ndarray) -> np.ndarray:
    """
    Compute the ranks for the data, handling ties by assigning the average rank.
    Used in Spearman correlation calculation.
    """
    n = len(a)
    idx = np.argsort(a)
    ranks = np.empty(n, dtype=np.float64)

    # 计算平均秩（处理 ties）
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[idx[j]] == a[idx[j+1]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1
        for k in range(i, j + 1):
            ranks[idx[k]] = avg_rank
        i = j + 1

    return ranks

@numba.njit
def l1_rank_distance(x: np.ndarray, y: np.ndarray):
    """
    L1 rank difference
    x, y: 1D numpy arrays of equal length
    """
    n = x.shape[0]
    dist = 0
    for i in range(n):
        diff = x[i] - y[i]
        if diff < 0:
            diff = -diff
        dist += diff
    return dist

@numba.njit
def kendall_tau_distance(x: np.ndarray, y: np.ndarray) -> int:
    """
    Kendall tau distance between two rankings, indicating the number of discordant pairs.
    x, y: 1D numpy arrays of equal length
    """
    n = x.shape[0]
    discordant_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (x[i] - x[j]) * (y[i] - y[j]) < 0:
                discordant_pairs += 1
    return discordant_pairs

@numba.njit(parallel=False, fastmath=False, cache=False)
def spearmanr_numba(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x)
    ry = rankdata(y)

    mx = np.mean(rx)
    my = np.mean(ry)

    num = 0.0
    dx = 0.0
    dy = 0.0

    for i in range(len(x)):
        vx = rx[i] - mx
        vy = ry[i] - my
        num += vx * vy
        dx += vx * vx
        dy += vy * vy
    if dx == 0.0 or dy == 0.0:
        return np.nan  # Indicate undefined correlation

    return num / np.sqrt(dx * dy)


@numba.njit(parallel=False, fastmath=False, cache=False)
def pearsonr_numba(x: np.ndarray, y: np.ndarray) -> float:
    n = x.size
    mean_x = 0.0
    mean_y = 0.0
    for i in prange(n):
        mean_x += x[i]
        mean_y += y[i]
    mean_x /= n
    mean_y /= n

    num = 0.0
    den_x = 0.0
    den_y = 0.0
    for i in prange(n):
        dx = x[i] - mean_x
        dy = y[i] - mean_y
        num += dx * dy
        den_x += dx * dx
        den_y += dy * dy
    if den_x == 0.0 or den_y == 0.0:
        return np.nan  # Indicate undefined correlation

    return num / np.sqrt(den_x * den_y)


@numba.njit(parallel=False, fastmath=False, cache=False)
def hamming_binary_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a.size != b.size:
        return np.nan
    return np.sum(a != b)


@numba.njit(parallel=False, fastmath=False, cache=False)
def jaccard_binary(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate the jaccard similarity. Same -> 0, different -> 1

    Args:
        a (np.ndarray): A binary array
        b (np.ndarray): Another binary array

    Returns:
        float: Similarity score, from 0 to 1
    """
    intersection = np.sum((a == 1) & (b == 1))
    union = np.sum((a == 1) | (b == 1))
    if union == 0:
        return 0.0
    return 1.0 - intersection / union

@numba.njit(parallel=False, fastmath=False, cache=False)
def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate the Euclidean distance between two samples.
    Note: The built-in euclidean distance function from numpy is fast enough, no need to implement a numba version.

    Args:
        a (np.ndarray): First sample array
        b (np.ndarray): Second sample array

    Returns:
        float: Euclidean distance between the two samples
    """
    return np.sqrt(np.sum((a - b) ** 2))


@numba.njit(parallel=False, fastmath=False, cache=False)
def non_pair_wise_accumulate_numba(
    distance_func,
    a: np.ndarray,
    b: np.ndarray,
) -> float:
    """Calculate the distance between two samples directly.
    Args:
        distance_func (callable): distance metric function
        a (np.ndarray): First sample array
        b (np.ndarray): Second sample array
    Returns:
        float: Distance between the two samples
    """
    return distance_func(a, b)

@numba.njit(parallel=False, fastmath=False, cache=False)
def pairwise_simple_sum_numba(
    distance_func, a: typed.List[np.ndarray], b: typed.List[np.ndarray]
) -> float:
    """Summaries the pairwise similarity scores across various situations.

    Args:
        distance_func (callable): distance metric function
        a (typed.List[np.ndarray]): A list of arrays. The number of arrays indicates the number of situations.
        b (typed.List[np.ndarray]): Another list of arrays

    Returns:
        float: Sum of similarity scores across all situations
    """
    sum: float = 0
    for i in range(len(a)):
        distance = distance_func(a[i], b[i])
        # 处理 NaN 值
        if not np.isnan(distance):
            sum += distance
    return sum

@numba.njit(parallel=False, fastmath=False, cache=False)
def pairwise_accumulate_numba(
    distance_func, a: typed.List[np.ndarray], b: typed.List[np.ndarray]
) -> float:
    """Summaries the pairwise similarity scores across various situations.

    Args:
        distance_func (callable): distance metric function
        a (typed.List[np.ndarray]): A list of arrays. The number of arrays indicates the number of situations.
        b (typed.List[np.ndarray]): Another list of arrays

    Returns:
        float: Average similarity score across all situations
    """
    sum: float = 0
    count: int = 0
    for i in range(len(a)):
        corr = distance_func(a[i], b[i])
        # 处理 NaN 值
        if not np.isnan(corr):
            sum += (1 - corr) / 2
            count += 1
    distance = sum / count if count > 0 else np.inf
    return distance

@numba.njit(parallel=False, fastmath=False, cache=False)
def check_nan(arr):
    all_nan = True
    for i in range(arr.size):
        if not np.isnan(arr[i]):
            all_nan = False
            break
    return all_nan  

@numba.njit
def nanmin_idx_numba(a):
    n = len(a)
    best_idx = -1
    best_value = np.inf

    for i in range(n):
        v = a[i]
        if not np.isnan(v):
            if v < best_value:
                best_value = v
                best_idx = i

    return best_idx


@numba.njit(parallel=False, fastmath=False, cache=False)
def predict_fitness_from_a_decision_vector_numba(
    accumulate_func,
    distance_func,
    x_target: typed.List[np.ndarray],
    X_train: typed.List[typed.List[np.ndarray]],
    y_train: np.ndarray,
):
    distances = np.array(
        [
            accumulate_func(distance_func, x_target, X_train[i])
            for i in prange(len(X_train))
        ]
    )
    all_inf = np.all(np.isinf(distances))
    if all_inf:
        # 如果所有距离都是 NaN，则返回第一个训练样本的标签
        return (np.inf,)
    neighbor_index = np.argmin(distances)
    neighbor_labels = y_train[neighbor_index]
    return (neighbor_labels,)


if __name__ == "__main__":
    # Example usage and testing
    a = np.array([1, 2, 3, 4, 5]*1000)
    b = np.array([5, 6, 7, 8, 7]*1000)
    start = time.time()
    for _ in range(100000):
        euclidean_distance(a, b)
    end = time.time()
    print("Time taken:", end - start)
    from numpy.linalg import norm
    start = time.time()
    for _ in range(100000):
        norm(a - b)
    end = time.time()
    print("Time taken:", end - start)