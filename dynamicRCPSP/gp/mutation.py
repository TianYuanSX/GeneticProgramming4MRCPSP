from deap.gp import PrimitiveTree, Primitive
import random


def mutHoistRandom(individual):
    """
    Implement the hoisting mutation operation
    :param individual: The tree to be mutated.
    :returns: A tuple of one tree.
    """
    # We don't want to "shrink" the root
    if len(individual) < 3 or individual.height <= 1:
        return (individual,)

    # Find all primitive nodes that can be hoisted
    iprims = []
    for i, node in enumerate(individual[1:], 1):
        if isinstance(node, Primitive) and node.ret in node.args:
            iprims.append((i, node))

    if len(iprims) != 0:
        index, prim = random.choice(iprims)
        rindex = random.choice(
            [
                i
                for i in range(
                    *individual.searchSubtree(index).indices(len(individual))
                )
                if individual[i].ret == prim.ret
            ]
        )
        rslice = individual.searchSubtree(rindex)
        subtree = individual[rslice]
        slice_ = individual.searchSubtree(index)
        individual[slice_] = subtree

    return (individual,)
