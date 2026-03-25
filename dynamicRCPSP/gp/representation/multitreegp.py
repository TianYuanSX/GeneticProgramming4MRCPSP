import copy
from typing import Hashable, Union
from functools import wraps
import random
from deap.gp import (
    PrimitiveTree,
    cxOnePoint,
    PrimitiveSet,
    cxOnePointLeafBiased,
    Terminal,
)

# typing
TREE_TYPE = str


class MultiPrimitiveTree(dict):
    def __init__(self, content: dict[Hashable, PrimitiveTree]):
        """Create a MultiPrimitiveTree from a dictionary.
        The key is a TerminalTypeEnum (ACTIVITY, MODE or INTEGRATED)

        """
        for type, subtree in content.items():
            self[type] = PrimitiveTree(subtree)

    @property
    def unique_features(self) -> set[str]:
        """Get the unique features in the MultiPrimitiveTree."""
        unique_features = set()
        for type, subtree in self.items():
            for node in subtree:
                if isinstance(node, Terminal):
                    unique_features.add(node.name)
        return unique_features
    @property
    def unique_features_per_type(self) -> dict[str, set[str]]:
        """Get the unique features in the MultiPrimitiveTree per tree type."""
        unique_features = {}
        for type, subtree in self.items():
            unique_features[type] = set()
            for node in subtree:
                if isinstance(node, Terminal):
                    unique_features[type].add(node.name)
        return unique_features

    def __str__(self) -> str:
        return str({type: str(ind) for type, ind in self.items()})
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MultiPrimitiveTree):
            return False
        if self.keys() != other.keys():
            return False
        return str(self) == str(other)

    @classmethod
    def from_string(
        cls,
        content: Union[dict[Hashable, str], str],
        pset: Union[PrimitiveSet, dict[Hashable, PrimitiveSet]],
    ):
        """Try to convert a dict which contains expression into a MultiPrimitiveTree given a
        a PrimitiveSet `pset`. The primirive set needs to contain every primitive
        present in the expression.
        {
            "activity": "add(a, b)" -> str,
            "mode": "mul(a, b)" -> str
        }
        =======>
        {
            "activity": add(a, b) -> PrimitiveTree,
            "mode": mul(a, b) -> PrimitiveTree
        }

        Args:
            content (dict): String representation of a Python expression.
            pset (dict): Primitive set from which primitives are selected.
        """
        _content: dict = None
        if isinstance(content, str):
            # try to convert the string into dict
            _content = eval(content)
        elif isinstance(content, dict):
            _content = content
        else:
            raise ValueError("Content should be either dict or str")
        tree_dict: dict = {}
        for type, string in _content.items():
            # convert type from strin to enum type
            _pset = None
            if isinstance(pset, PrimitiveSet):
                _pset = pset
            elif isinstance(pset, dict):
                if not pset.get(type, None):
                    raise ValueError(f"{type} is not in {pset=}")
                _pset = pset[type]
            else:
                raise ValueError(f"pset should be PrimitiveSet or dict")

            tree_dict[type] = PrimitiveTree.from_string(string, _pset)
        return MultiPrimitiveTree(tree_dict)
    @classmethod
    def replace_features_with_another_feature(
        cls,
        multi_tree_gp_individual: "MultiPrimitiveTree",
        to_be_replaced_features: Union[
            dict[TREE_TYPE, list[str]], dict[TREE_TYPE, str]
        ],
        new_feature_str: str,
        pset: PrimitiveSet,
    ) -> "MultiPrimitiveTree":
        """
        Replace multiple features in a tree with another feature.
        Args:
            multi_tree_gp_individual: MultiPrimitiveTree
                The individual in which the features are replaced.
            to_be_replaced_features: Union[dict[TREE_TYPE, list[str]], dict[TREE_TYPE, str]]
                The feature(s) to be replaced. It can be a dictionary mapping tree types to a list of strings or a single string.
            new_feature_str: str
                The new feature to replace the old features with.
            pset: PrimitiveSet
                The primitive set from which the new feature is selected. The new feature should be present in the primitive set.

        Returns:
            MultiPrimitiveTree: A new MultiPrimitiveTree with the specified features replaced.
        """
        if not isinstance(multi_tree_gp_individual, MultiPrimitiveTree):
            raise TypeError(
                f"multi_tree_gp_individual should be MultiPrimitiveTree, got {type(multi_tree_gp_individual)}"
            )
        new_gp_individual = copy.deepcopy(multi_tree_gp_individual)
        del new_gp_individual.fitness.values  # new GP individual should not have fitness values
        new_feature_obj = pset.mapping[new_feature_str]
        # check the tree types
        for tree_type, features in to_be_replaced_features.items():
            if tree_type not in multi_tree_gp_individual:
                raise ValueError(
                    f"Tree type {tree_type} is not in the individual {multi_tree_gp_individual.keys()}"
                )
            if isinstance(features, str):
                features = [features]
            for node_idx in range(len(multi_tree_gp_individual[tree_type])):
                if (
                    isinstance(multi_tree_gp_individual[tree_type][node_idx], Terminal)
                    and multi_tree_gp_individual[tree_type][node_idx].name in features
                ):
                    # replace the feature with the new feature
                    new_gp_individual[tree_type][node_idx] = new_feature_obj
                    
        return new_gp_individual




def cxOnePoint_type_wise(ind1: MultiPrimitiveTree, ind2: MultiPrimitiveTree):
    """Exchange subtrees between each individual with the same tree type

    Args:
        ind1 (MultiPrimitiveTree): First tree participating in the crossover
        ind2 (MultiPrimitiveTree): Second tree participating in the crossover

    Retutrn:
        A tuple of two trees
    """
    if ind1.keys() != ind2.keys():
        raise ValueError("ind1 and ind2 doesn't have the same tree type")
    keys = ind1.keys()
    for k in keys:
        ind1[k], ind2[k] = cxOnePoint(ind1=ind1[k], ind2=ind2[k])
    return ind1, ind2


def cxOnePoint_type_wise_leaf_biased(
    ind1: MultiPrimitiveTree, ind2: MultiPrimitiveTree, termpb=0.1
):
    """Exchange subtrees between each individual with the same tree type

    Args:
        ind1 (MultiPrimitiveTree): First tree participating in the crossover
        ind2 (MultiPrimitiveTree): Second tree participating in the crossover

    Retutrn:
        A tuple of two trees
    """
    if ind1.keys() != ind2.keys():
        raise ValueError("ind1 and ind2 doesn't have the same tree type")
    keys = ind1.keys()
    for k in keys:
        ind1[k], ind2[k] = cxOnePointLeafBiased(
            ind1=ind1[k], ind2=ind2[k], termpb=termpb
        )
    return ind1, ind2

from dynamicRCPSP.gp.crossover import cxFairSize
def multi_tree_cxFairSize(ind1: MultiPrimitiveTree, ind2: MultiPrimitiveTree, termpb=0.1):
    """Exchange subtrees between each individual with the same tree type

    Args:
        ind1 (MultiPrimitiveTree): First tree participating in the crossover
        ind2 (MultiPrimitiveTree): Second tree participating in the crossover

    Retutrn:
        A tuple of two trees
    """
    if ind1.keys() != ind2.keys():
        raise ValueError("ind1 and ind2 doesn't have the same tree type")
    keys = ind1.keys()
    for k in keys:
        ind1[k], ind2[k] = cxFairSize(
            ind1=ind1[k], ind2=ind2[k], termpb=termpb
        )
    return ind1, ind2

def multi_tree_mutate(
    individual: MultiPrimitiveTree, expr, pset, mutate_func: callable
):
    for k in individual.keys():
        mutate_func(individual[k], expr[k], pset[k])
    return (individual,)

def multi_tree_shrink_mutate(
    individual: MultiPrimitiveTree, mutate_func: callable
):
    for k in individual.keys():
        mutate_func(individual[k])
    return (individual,)



######################################
# Multi-tree GP bloat control decorators        #
######################################


def staticLimit(key, max_value):
    """Implement a static limit on some measurement on a GP tree, as defined
    by Koza in [Koza1989]. It may be used to decorate both crossover and
    mutation operators. When an invalid (over the limit) child is generated,
    it is simply replaced by one of its parents, randomly selected.

    This operator can be used to avoid memory errors occurring when the tree
    gets higher than 90 levels (as Python puts a limit on the call stack
    depth), because it can ensure that no tree higher than this limit will ever
    be accepted in the population, except if it was generated at initialization
    time.

    :param key: The function to use in order the get the wanted value. For
                instance, on a GP tree, ``operator.attrgetter('height')`` may
                be used to set a depth limit, and ``len`` to set a size limit.
    :param max_value: The maximum value allowed for the given measurement.
    :returns: A decorator that can be applied to a GP operator using \
    :func:`~deap.base.Toolbox.decorate`

    .. note::
       If you want to reproduce the exact behavior intended by Koza, set
       *key* to ``operator.attrgetter('height')`` and *max_value* to 17.

    .. [Koza1989] J.R. Koza, Genetic Programming - On the Programming of
        Computers by Means of Natural Selection (MIT Press,
        Cambridge, MA, 1992)

    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            keep_inds = [copy.deepcopy(ind) for ind in args]
            new_inds = list(func(*args, **kwargs))
            for i, ind in enumerate(new_inds):
                for type, sub_ind in ind.items():
                    if key(sub_ind) > max_value[type]:
                        new_inds[i][type] = random.choice(keep_inds)[type]
            return new_inds

        return wrapper

    return decorator
