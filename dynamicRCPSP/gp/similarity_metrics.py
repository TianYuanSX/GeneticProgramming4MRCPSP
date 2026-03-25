def hamming_distance(ind1, ind2)->float:
    """Calculate the Hamming distance between two individuals.
        0 means identical, 1 means completely different.
    """
    from sklearn.metrics import pairwise_distances
    all_features = sorted(ind1.unique_features.union(ind2.unique_features))
    vec_1 = [1 if feature in ind1.unique_features else 0 for feature in all_features]
    vec_2 = [1 if feature in ind2.unique_features else 0 for feature in all_features]
    if len(all_features)==0:
        return 0.0
    return pairwise_distances([vec_1], [vec_2], metric="hamming")[0][0]

def jaccard_distance(ind1, ind2)->float:
    """Calculate the Jaccard distance between two individuals.
        0 means identical, 1 means completely different.
    """
    intersection = ind1.unique_features.intersection(ind2.unique_features)
    union = ind1.unique_features.union(ind2.unique_features)
    if len(union) == 0:
        return 0.0
    return 1 - len(intersection) / len(union)