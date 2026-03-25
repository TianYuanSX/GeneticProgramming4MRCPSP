import copy
from functools import wraps
import random
from deap import gp as deapgp
import sys
import warnings
from deap.gp import MetaEphemeral, PrimitiveSet
from typing import Tuple


class NonDelayFactorGP(object):
    def __init__(self, content: Tuple[float, list]):
        self.factor = content[0]
        self.tree = deapgp.PrimitiveTree(content[1])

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
        tree = deapgp.PrimitiveTree.from_string(tree_str, pset)
        return NonDelayFactorGP((float(factor), tree))


def mutUniformTreeOnly(individual, expr, pset):
    mutUniform(individual.tree, expr, pset)
    return (individual,)


def mutUniformTreeFactorHalf(individual, expr, pset):
    if random.random() < 0.3:
        individual.factor = random.uniform(0, 1.0)
    mutUniform(individual.tree, expr, pset)
    return (individual,)


def cxOnePoint(ind1: NonDelayFactorGP, ind2: NonDelayFactorGP):
    ind1.tree, ind2.tree = deapgp.cxOnePointLeafBiased(ind1.tree, ind2.tree, 0.1)
    return ind1, ind2


######################################
# GP Program generation functions    #
######################################


def genFull(
    pset: PrimitiveSet,
    min_,
    max_,
    type_=None,
):
    """Generate an expression where each leaf has the same depth
    between *min* and *max*.

    :param pset: Primitive set from which primitives are selected.
    :param min_: Minimum height of the produced trees.
    :param max_: Maximum Height of the produced trees.
    :param type_: The type that should return the tree when called, when
                  :obj:`None` (default) the type of :pset: (pset.ret)
                  is assumed.
    :returns: A full tree with all leaves at the same depth.
    """

    def condition(height, depth):
        """Expression generation stops when the depth is equal to height."""
        return depth == height

    return generate(
        pset, min_, max_, condition, type_
    )


def genGrow(
    pset: PrimitiveSet,
    min_,
    max_,
    type_=None,
):
    """Generate an expression where each leaf might have a different depth
    between *min* and *max*.

    :param pset: Primitive set from which primitives are selected.
    :param min_: Minimum height of the produced trees.
    :param max_: Maximum Height of the produced trees.
    :param type_: The type that should return the tree when called, when
                  :obj:`None` (default) the type of :pset: (pset.ret)
                  is assumed.
    :returns: A grown tree with leaves at possibly different depths.
    """

    def condition(height, depth):
        """Expression generation stops when the depth is equal to height
        or when it is randomly determined that a node should be a terminal.
        """
        return depth == height or (
            depth >= min_ and random.random() < pset.terminalRatio
        )

    return generate(
        pset, min_, max_, condition, type_
    )


def ConditionGenHalfAndHalf(
    pset, min_, max_, constant_factor=None
) -> NonDelayFactorGP:
    tree = genHalfAndHalf(pset, min_, max_)
    if constant_factor is not None:
        factor = constant_factor
    else:
        factor = random.uniform(0, 1.0)
    return factor, tree


def genHalfAndHalf(pset, min_, max_, type_=None):
    """Generate an expression with a PrimitiveSet *pset*.
    Half the time, the expression is generated with :func:`~deap.gp.genGrow`,
    the other half, the expression is generated with :func:`~deap.gp.genFull`.

    :param pset: Primitive set from which primitives are selected.
    :param min_: Minimum height of the produced trees.
    :param max_: Maximum Height of the produced trees.
    :param type_: The type that should return the tree when called, when
                  :obj:`None` (default) the type of :pset: (pset.ret)
                  is assumed.
    :returns: Either, a full or a grown tree.
    """
    method = random.choice((genGrow, genFull))
    return method(pset, min_, max_, type_)

from dynamicRCPSP.simulator.base_simulator import simulator_status, percentage_value
def generate(pset, min_, max_, condition, type_=None):
    """Generate a tree as a list of primitives and terminals in a depth-first
    order. The tree is built from the root to the leaves, and it stops growing
    the current branch when the *condition* is fulfilled: in which case, it
    back-tracks, then tries to grow another branch until the *condition* is
    fulfilled again, and so on. The returned list can then be passed to the
    constructor of the class *PrimitiveTree* to build an actual tree object.

    :param pset: Primitive set from which primitives are selected.
    :param min_: Minimum height of the produced trees.
    :param max_: Maximum Height of the produced trees.
    :param condition: The condition is a function that takes two arguments,
                      the height of the tree to build and the current
                      depth in the tree.
    :param type_: The type that should return the tree when called, when
                  :obj:`None` (default) the type of :pset: (pset.ret)
                  is assumed.
    :returns: A grown tree with leaves at possibly different depths
              depending on the condition function.
    """
    if type_ is None:
        type_ = pset.ret
    expr = []
    height = random.randint(min_, max_)
    stack = [(0, type_)]
    while len(stack) != 0:
        depth, type_ = stack.pop()
        # 如果要生成的是simulator_status或者percentage_value，那么直接从terminal中随机选取一个
        # 此处是保证condition部分的深度为1
        if type_ == simulator_status or type_ == percentage_value:
            term = random.choice(pset.terminals[type_])
            expr.append(term)
            continue
        if condition(height, depth):
            try:
                term = random.choice(pset.terminals[type_])
            except IndexError:
                _, _, traceback = sys.exc_info()
                raise IndexError(
                    "The gp.generate function tried to add "
                    "a terminal of type '%s', but there is "
                    "none available." % (type_,)
                ).with_traceback(traceback)
            if type(term) is MetaEphemeral:
                term = term()
            expr.append(term)
        else:
            try:
                prim = random.choice(pset.primitives[type_])
            except IndexError:
                _, _, traceback = sys.exc_info()
                raise IndexError(
                    "The gp.generate function tried to add "
                    "a primitive of type '%s', but there is "
                    "none available." % (type_,)
                ).with_traceback(traceback)
            expr.append(prim)
            for arg in reversed(prim.args):
                stack.append((depth + 1, arg))
    return expr




######################################
# Vector GP bloat control decorators        #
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


######################################
# GP Mutations                       #
######################################
def mutUniform(individual, expr, pset):
    """Randomly select a point in the tree *individual*, then replace the
    subtree at that point as a root by the expression generated using method
    :func:`expr`.

    此处为VecotrGP做了修改，不会对根节点（avg/min/max）进行变异，只会对树的子节点进行变异

    :param individual: The tree to be mutated.
    :param expr: A function object that can generate an expression when
                 called.
    :returns: A tuple of one tree.
    """
    index = random.randrange(1, len(individual))
    slice_ = individual.searchSubtree(index)
    type_ = individual[index].ret
    individual[slice_] = expr(pset=pset, type_=type_)
    return (individual,)
