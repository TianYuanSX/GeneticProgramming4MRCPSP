import copy
from functools import wraps
import numpy.ma
import random
from deap import gp
from typing import Tuple


class NonDelayFactorGP(object):
    def __init__(self, content: Tuple[float, list]):
        self.factor = content[0]
        self.tree = gp.PrimitiveTree(content[1])

    def __str__(self) -> str:
        return f"{self.factor} * {self.tree}"

    def __repr__(self) -> str:
        return f"NonDelayFactorGP({self.factor}, {self.tree})"

    def __eq__(self, value: object) -> bool:
        return self.factor == value.factor and str(self.tree) == str(value.tree)

    def __len__(self) -> int:
        return len(self.tree)

    def from_string(string: str, pset):
        factor, tree_str = string.split("*")
        tree = gp.PrimitiveTree.from_string(tree_str, pset)
        return NonDelayFactorGP((float(factor), tree))
    
    @property
    def unique_features(self):
        features = set()
        for node in self.tree:
            if isinstance(node, gp.Terminal):
                features.add(node.name)
        return features


def genHalfAndHalf(pset, min_, max_, constant_factor=None) -> NonDelayFactorGP:
    tree = gp.genHalfAndHalf(pset, min_, max_)
    if constant_factor is not None:
        factor = constant_factor
    else:
        factor = random.uniform(0, 1.0)
    return factor, tree


def mutUniformTreeOnly(individual, expr, pset):
    gp.mutUniform(individual.tree, expr, pset)
    return (individual,)


def mutUniformTreeFactorHalf(individual, expr, pset):
    if random.random() < 0.3:
        individual.factor = random.uniform(0, 1.0)
    gp.mutUniform(individual.tree, expr, pset)
    return (individual,)


def cxOnePoint(ind1: NonDelayFactorGP, ind2: NonDelayFactorGP):
    ind1.tree, ind2.tree = gp.cxOnePointLeafBiased(ind1.tree, ind2.tree, 0.1)
    return ind1, ind2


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
                if key(ind.tree) > max_value:
                    new_inds[i] = random.choice(keep_inds)
            return new_inds

        return wrapper

    return decorator
