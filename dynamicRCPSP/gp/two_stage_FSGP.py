import copy
from deap import tools, base, gp
from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
import dynamicRCPSP.problem.scenario_manager
import random
from typing import Dict, List, Union, Iterable
from functools import partial
from discrete_optimization.facility.solvers.gphh_facility import distance


def pick_node(
    individual: gp.PrimitiveTree,
    nonterminal_prob: float = 0.5,
    terminal_prob: float = 0.5,
    root_prob: float = 0,
) -> int:
    """
    * KozaNodeSelector is a GPNodeSelector which picks nodes in trees a-la Koza I,
    * with the addition of having a probability of always picking the root.
    * The method divides the range 0.0...1.0 into four probability areas:

    <ul>
    <li>One area specifies that the selector must pick a terminal.
    <li>Another area specifies that the selector must pick a nonterminal (if there is one, else a terminal).
    <li>The third area specifies that the selector pick the root node.
    <li>The fourth area specifies that the selector pick any random node.
    </ul>

    * <p>The KozaNodeSelector chooses by probability between these four situations.
    * Then, based on the situation it has picked, it selects either a random
    * terminal, nonterminal, root, or arbitrary node from the tree and returns it.

    """
    rnd: float = random.random()
    terminals: list[int] = []
    non_terminals: list[int] = []
    for idx, node in enumerate(individual):
        if isinstance(node, gp.Primitive):
            non_terminals.append(idx)
        elif isinstance(node, gp.Terminal):
            terminals.append(idx)
    if rnd > nonterminal_prob + terminal_prob + root_prob:  # pick anyone
        return random.randrange(len(individual))
    elif rnd > nonterminal_prob + terminal_prob:  # pick the root
        return 0
    elif rnd > nonterminal_prob:  # pick terminals
        return random.choice(terminals)
    else:  # pick non-terminals if you can
        if non_terminals:
            return random.choice(non_terminals)
        else:
            return random.choice(terminals)


def mutBiased(
    individual,
    expr,
    pset,
    nonterminal_prob: float = 0.5,
    terminal_prob: float = 0.5,
    root_prob: float = 0,
):
    index = pick_node(
        individual=individual,
        nonterminal_prob=nonterminal_prob,
        terminal_prob=terminal_prob,
        root_prob=root_prob,
    )
    slice_ = individual.searchSubtree(index)
    type_ = individual[index].ret
    individual[slice_] = expr(pset=pset, type_=type_)
    return (individual,)


def frequency_feature_selection(population, pset) -> List[str]:
    # reutn: pset
    if len(population) == 0:
        raise ValueError("Population is empty, cannot perform feature selection.")
    from collections import Counter

    counters = {
        "ordering": Counter(),
        "selection": Counter(),
    }
    for ind in population:
        for type, tree in ind:
            counters[type].update(
                [node.value for node in tree if isinstance(node, gp.Terminal)]
            )

    return counters


def occurrence_feature_selection(
    population, pset: gp.PrimitiveSet
) -> Dict[str, List[str]]:
    def cumulative_frequency_coverage(vote_log:dict, coverage_rate=0.8):
        # sort the features by their vote
        sorted_features = sorted(vote_log.items(), key=lambda x: x[1], reverse=True)
        total_votes = sum(vote_log.values())
        accumulated_votes = 0
        selected_features = []
        for feature, votes in sorted_features:
            accumulated_votes += votes
            selected_features.append(feature)
            if accumulated_votes / total_votes >= coverage_rate:
                break
        return selected_features
    # 如果这个feature在超过半数的个体中出现，则认为它是一个重要的feature
    selected_features = {
        "ordering": [],
        "selection": [],
    }
    vote_log = {
        "ordering": {},
        "selection": {},
    }
    if len(population) == 0:
        raise ValueError("Population is empty, cannot perform feature selection.")
    for type in ["ordering", "selection"]:
        for feature in pset.terminals[object]:
            vote = 0
            for ind in population:
                for node in ind[type]:
                    if isinstance(node, gp.Terminal) and node.value == feature.value:
                        vote += 1
                        break
            vote_log[type][feature.value] = vote
            if vote > len(population) / 2:
                selected_features[type].append(feature.value)
        # if no features are selected, we calculate fill the selected features until a accumulated rate is reached
    for type in selected_features:
        if len(selected_features[type]) == 0:
            selected_features[type]=cumulative_frequency_coverage(vote_log[type])
    return selected_features


def contribution_vote_feature_selection(population, pset, evaluate_func, instance_provider, logger:list[dict]=None):
    def cumulative_frequency_coverage(vote_log:dict, coverage_rate=0.8):
        # sort the features by their vote
        sorted_features = sorted(vote_log.items(), key=lambda x: x[1], reverse=True)
        total_votes = sum(vote_log.values())
        accumulated_votes = 0
        selected_features = []
        for feature, votes in sorted_features:
            accumulated_votes += votes
            selected_features.append(feature)
            if accumulated_votes / total_votes >= coverage_rate:
                break
        return selected_features
        
    # 如果这个feature在超过半数的个体中出现，则认为它是一个重要的feature
    selected_features = {
        "ordering": [],
        "selection": [],
    }
    from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree

    if len(population) == 0:
        raise ValueError("Population is empty, cannot perform feature selection.")
    vote_log = {
        "ordering": {},
        "selection": {},
    }
    for type in ["ordering", "selection"]:
        for feature in pset[type].terminals[object]:
            vote_log[type][feature.value] = 0
            vote = 0
            for ind in population:
                constant_replaced_ind = (
                    MultiPrimitiveTree.replace_features_with_another_feature(
                        ind, {type: feature.value}, "c_ONE", pset['all']
                    )
                )
                if str(constant_replaced_ind) == str(ind):
                    # if no terminal in the replaced individual was changed, skip
                    continue
                constant_replaced_ind.fitness.values=evaluate_func(
                        constant_replaced_ind,
                        batch_provider=instance_provider)
                diff = constant_replaced_ind.fitness.values[0] - ind.fitness.values[0]
                if diff > 0:  # if the feature contributes to the fitness
                    vote += 1
                if logger is not None:
                    logger.append({
                        "gen": instance_provider.cur_sample_index,
                        "tree": str(ind),
                        "feature": feature.value,
                        "tree_type": type,
                        "original_fitness": ind.fitness.values[0],
                        "fitness_after_replacement": constant_replaced_ind.fitness.values[0],
                    })
            # if the feature contributes to the fitness in more than half of the population
            # then we consider it as a selected feature
            vote_log[type][feature.value] = vote
            if vote > len(population) / 2:
                selected_features[type].append(feature.value)

    # if no features are selected, we calculate fill the selected features until a accumulated rate is reached
    # for type in selected_features:
    #     if len(selected_features[type]) == 0:
    #         selected_features[type]=cumulative_frequency_coverage(vote_log[type])
    return selected_features

def contribution_individual_feature_selection(population, pset, evaluate_func, instance_provider, logger:list[dict]=None):
    """
    pset: A dictionary of PrimitiveSet for each type of tree, e.g., {"ordering": pset_ordering, "selection": pset_selection, "all": pset_all}
    """
        
    # 如果这个feature在超过半数的个体中出现，则认为它是一个重要的feature
    selected_features = {
        "ordering": [],
        "selection": [],
    }
    MINIMAL_GROUP_SIZE = 4  # minimal number of individuals that a feature should contribute to be selected
    from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree

    if len(population) == 0:
        raise ValueError("Population is empty, cannot perform feature selection.")
    
    for type in ["ordering", "selection"]:
        for feature in pset[type].terminals[object]:
            individual_found_count = 0 # the number of individuals that contain this feature
            feature_contribution_count = 0 # the number of individuals that this feature contributes to
            for ind in population:
                constant_replaced_ind = (
                    MultiPrimitiveTree.replace_features_with_another_feature(
                        ind, {type: feature.value}, "c_ONE", pset['all']
                    )
                )
                if str(constant_replaced_ind) == str(ind):
                    # if no terminal in the replaced individual was changed, skip
                    continue
                individual_found_count += 1
                constant_replaced_ind.fitness.values=evaluate_func(
                        constant_replaced_ind,
                        batch_provider=instance_provider)
                diff = constant_replaced_ind.fitness.values[0] - ind.fitness.values[0]
                if diff > 0:  # if the feature contributes to the fitness
                    feature_contribution_count += 1
                #     print(f"Feature {feature.value} in tree {type} contributes positively on individual {ind}, diff: {diff}")
                # if diff < 0:
                #     print(f"Warning: feature {feature.value} in tree {type} has negative contribution on individual {ind}, diff: {diff}")
                if logger is not None:
                    logger.append({
                        "gen": instance_provider.cur_sample_index,
                        "tree": str(ind),
                        "feature": feature.value,
                        "tree_type": type,
                        "original_fitness": ind.fitness.values[0],
                        "fitness_after_replacement": constant_replaced_ind.fitness.values[0],
                    })
            # if the feature contributes to the fitness in more than half of the population
            # then we consider it as a selected feature
            if individual_found_count >= MINIMAL_GROUP_SIZE and feature_contribution_count > individual_found_count // 2:
                selected_features[type].append(feature.value)
            else: 
                print(f"Feature {feature.value} in tree {type} is not selected, found in {individual_found_count} individuals, contributes in {feature_contribution_count} individuals.")


    return selected_features

def mark_weights_only_terminals(pop:List[MultiPrimitiveTree], selected_features: Dict[str, List[str]]):
    """
    Calculate the weights of each subtree in the population.

    Args:
        pop: The population of individuals.
        selected_features: The features selected for each subtree.
    """
    for ind in pop:
        for tree_type, tree in ind.items():
            tree: gp.PrimitiveTree
            weights = []
            # go through each subtree
            for idx in range(len(tree)):
                sub_idx = tree.searchSubtree(idx)
                sum_weight = 0
                weight = 0
                for sub in range(sub_idx.start, sub_idx.stop):
                    node = tree[sub]
                    if isinstance(node, gp.Terminal):
                        sum_weight += 1
                        if node.value in selected_features[tree_type]:
                            weight += 1
                # avoid division by zero
                subtree_weight = weight / sum_weight if sum_weight > 0 else 0
                weights.append(subtree_weight)
            # set the weights to the tree
            tree.subtree_weights = weights
    

def nothing_to_do_population_process(population, pset):
    """
    This function is used to return the population as it is, without any changes.
    It is useful when you want to skip the variation step in the evolutionary process.
    """
    return population


def constant_value_replacement_population_process(population, selected_features, pset, constant_feature_str='c_ONE'):
    from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
    new_population = []
    for individual in population:
        new_gp_individual = copy.deepcopy(individual)
        # replace the features with the constant feature
        to_be_replaced_features = {
            "ordering": selected_features["ordering"],
            "selection": selected_features["selection"],
        }
        if not to_be_replaced_features["ordering"] and not to_be_replaced_features["selection"]:
            # if no features are selected, return the individual as it is
            new_population.append(new_gp_individual)
            continue
        new_gp_individual = MultiPrimitiveTree.replace_features_with_another_feature(
            new_gp_individual,
            to_be_replaced_features,
            constant_feature_str,
            pset,
        )
        new_population.append(new_gp_individual)
    # return the new population with the constant feature replaced

    return new_population


def varOr(population, toolbox, cxpb: float, mutpb: float):
    assert (cxpb + mutpb) <= 1.0, (
        "The sum of the crossover, mutation and reproduction probabilities must be smaller "
        "or equal to 1.0."
    )

    offspring = [toolbox.clone(ind) for ind in population]
    max_idx = len(population) - 1
    cur: int = 0
    while cur != max_idx:
        op_choice = random.random()
        if op_choice < cxpb:  # Apply crossover
            if cur == max_idx - 1:
                continue
            offspring[cur], offspring[cur + 1] = toolbox.mate(
                offspring[cur], offspring[cur + 1]
            )
            del offspring[cur].fitness.values, offspring[cur + 1].fitness.values
            cur += 2
        elif op_choice < cxpb + mutpb:  # Apply mutation
            (offspring[cur],) = toolbox.mutate(offspring[cur])
            del offspring[cur].fitness.values
            cur += 1
        else:  # Apply reproduction
            cur += 1

    return offspring

def fitness_clear(pop, radius: float = 0, capacity: int = 1) -> list:
    """
    Clear the population by removing individuals that are too similar to each other.
    This is done by removing individuals that are within a certain radius of each other.
    """
    # 先排序：fitness 升序，tree_size 升序（假设 fitness 越小越好）
    sorted_individuals = sorted(pop, key=lambda ind: (ind.fitness.values[0], len(ind['selection']) + len(ind['ordering'])))

    # 用一个 dict 记录每个 fitness 对应的最小 tree_size 个体
    fitness_dict = {}
    for ind in sorted_individuals:
        if ind.fitness.values[0] not in fitness_dict:
            fitness_dict[ind.fitness.values[0]] = ind  # 只记录第一个（tree_size 最小的）

    # 按 fitness 排序后的前 n 个唯一 fitness 个体
    return list(fitness_dict.values())

def niche_clear(pop, radius: float = 0, capacity: int = 1, method: str = "hamming") -> list:
    """Clear the population by removing individuals that are too similar to each other based on their features.

    Args:
        pop (list): A population of individuals.
        radius (float, optional): The radius within which to consider individuals as similar. Defaults to 0.
        capacity (int, optional): The maximum number of similar individuals to keep. Defaults to 1.
        method (str, optional): The method to use for measuring similarity. Defaults to "hamming".

    Raises:
        ValueError: If the method is not recognized.

    Returns:
        list: A list of individuals that are not too similar to each other in terms of unique features.
    """

    # 先排序：fitness 升序，tree_size 升序（假设 fitness 越小越好）
    distance_fn = None
    match method:
        case "hamming":
            from dynamicRCPSP.gp.similarity_metrics import hamming_distance
            distance_fn = hamming_distance
        case "jaccard":
            from dynamicRCPSP.gp.similarity_metrics import jaccard_distance
            distance_fn = jaccard_distance
        case _:
            raise ValueError(f"Unknown method: {method}")

    fitness_unique_population = fitness_clear(pop,0, capacity)
    if method == "fitness":
        return fitness_unique_population
    
    for i in range(len(fitness_unique_population)):
        size = 1
        for j in range(i + 1, len(fitness_unique_population)):
            dist = distance_fn(fitness_unique_population[i], fitness_unique_population[j])
            if dist <= radius:
                size += 1
        if size > capacity:
            fitness_unique_population[i] = None
            print(f"Individual {i} is removed due to capacity limit, size: {size}")
    return [ind for ind in fitness_unique_population if ind is not None]

def load_elites(population, n_elites: int) -> list:
    assert (
        len(population) > n_elites
    ), f"The number of elites for popluation ({n_elites}) exceeds the actual size of the population({len(population)})."
    sorted_population = sorted(
        population, key=lambda ind: ind.fitness.values[0], reverse=False
    )
    return sorted_population[0:n_elites]


def TwoStageFSGP(
    population: Iterable,
    toolbox: base.Toolbox,
    cxpb: float,
    mutpb: float,
    n_elite: int,
    pop_size: int,
    sgen: int,
    ngen: int,
    batch_provider: dynamicRCPSP.problem.scenario_manager.BatchProvider,
    stats: tools.Statistics = None,
    halloffame: tools.HallOfFame = None,
    verbose=__debug__,
    logbook: tools.Logbook = None,
    skip_initial_evaluation: bool = False,
    selected_features: Dict[str, List[str]] = None,
    clearing: bool = False,
    clearing_method: str = "hamming",
    clearing_radius: float = 0,
    clearing_capacity: int = 1,
):
    if logbook is None:
        logbook = tools.Logbook()
        logbook.header = ["gen", "nevals"] + (stats.fields if stats else [])

    evaluate = partial(toolbox.evaluate, batch_provider=batch_provider)
    if not skip_initial_evaluation:
        # update training data set each generation
        fitnesses = toolbox.map(evaluate, population)
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit
        if clearing:
            population = niche_clear(population, radius=clearing_radius, capacity=clearing_capacity)
        # Add current pop into pop_archive
        logbook.chapters["population_archive"].extend(
            [
                {
                    "gen": sgen,
                    "tree": str(ind),
                    "training_fitness": ind.fitness.values[0],
                }
                for ind in population
            ]
        )

        # Update hall of fame and do the validation test
        if halloffame is not None:
            halloffame.update(population)
        # if validation set is specified, run the validation test
        best_ind_record = {}
        best_ind_record["training_fitness"] = halloffame[0].fitness.values[0]
        best_ind_record["tree"] = str(halloffame[0])

        record = stats.compile(population) if stats else {}
        # Add other records to logbook
        record["generation_best"] = best_ind_record
        # Write record to logbook
        logbook.record(gen=sgen, **record)
        if verbose:
            print(logbook.stream)

    # Begin the generational process
    for gen in range(
        sgen + 1, ngen + 1
    ):  # sgen is the start generation, ngen is the end generation
        if selected_features:
            # mark the weights of each subtree in the population
            mark_weights_only_terminals(population, selected_features)
        # Select the next generation individuals
        offspring = toolbox.select(population, pop_size - n_elite)
        # Vary the pool of individuals
        offspring = varOr(offspring, toolbox, cxpb, mutpb)
        offspring += load_elites(population, n_elite)
        # update training data set each generation
        batch_provider.rotate_batch()

        fitnesses = toolbox.map(evaluate, offspring)
        for ind, fit in zip(offspring, fitnesses):
            ind.fitness.values = fit

        # Update the hall of fame with the generated individuals
        if halloffame is not None:
            halloffame.update(offspring)
        # if validation set is specified, run the validation test
        best_ind_record = {}
        best_ind_record["training_fitness"] = halloffame[0].fitness.values[0]
        best_ind_record["tree"] = str(halloffame[0])

        if clearing:
            offspring = niche_clear(offspring, radius=0.1, capacity=1)
        # Replace the current population by the offspring
        population[:] = offspring
        # Add current pop into pop_archive
        logbook.chapters["population_archive"].extend(
            [
                {
                    "gen": gen,
                    "tree": str(ind),
                    "training_fitness": ind.fitness.values[0],
                }
                for ind in population
            ]
        )

        # Append the current generation statistics to the logbook
        record = stats.compile(population) if stats else {}
        # Add other records to logbook
        record["generation_best"] = best_ind_record

        logbook.record(gen=gen, **record)
        if verbose:
            print(logbook.stream)

    return population, logbook
