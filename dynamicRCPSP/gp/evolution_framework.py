from deap import tools, base, gp
import dynamicRCPSP.problem.scenario_manager
import random
from typing import Union, Iterable
from functools import partial
import pickle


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


def load_elites(population, n_elites: int) -> list:
    assert (
        len(population) > n_elites
    ), f"The number of elites for popluation ({n_elites}) exceeds the actual size of the population({len(population)})."
    sorted_population = sorted(
        population, key=lambda ind: ind.fitness.values[0], reverse=False
    )
    return sorted_population[0:n_elites]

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

def standard_gp(
    population: Iterable,
    toolbox: base.Toolbox,
    cxpb: float,
    mutpb: float,
    n_elite: int,
    pop_size: int,
    ngen: int,
    batch_provider: dynamicRCPSP.problem.scenario_manager.BatchProvider,
    stats: tools.Statistics = None,
    halloffame: tools.HallOfFame = None,
    pop_archive: list = None,
    checkpoint: Union[str, None] = None,
    verbose=True,
):
    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals"] + (stats.fields if stats else [])

    # Evaluate the individuals with an invalid fitness under training set
    invalid_ind = [ind for ind in population if not ind.fitness.valid]
    # update training data set each generation
    evaluate = partial(toolbox.evaluate, batch_provider=batch_provider)
    fitnesses = toolbox.map(evaluate, invalid_ind)
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit

    # Add current pop into pop_archive
    logbook.chapters["population_archive"].extend(
        [
            {"gen": 0, "tree": str(ind), "training_fitness": ind.fitness.values[0]}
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
    logbook.record(gen=0, **record)
    if verbose:
        print(logbook.stream)

    # Begin the generational process
    for gen in range(1, ngen + 1):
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
        
        # Replace the current population by the offspring
        population[:] = offspring
        # Add current pop into pop_archive
        logbook.chapters["population_archive"].extend(
            [
                {"gen": gen, "tree": str(ind), "training_fitness": ind.fitness.values[0]}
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
        if checkpoint:
            with open(checkpoint, "wb") as f:
                pickle.dump((logbook), f)

    return population, logbook


def IndependentMultiPopulationGP(
    population: Iterable,
    toolbox: base.Toolbox,
    cxpb: float,
    mutpb: float,
    n_elite: int,
    ngen: int,
    batch_provider: dynamicRCPSP.problem.scenario_manager.BatchProvider,
    stats: tools.Statistics = None,
    halloffame: tools.HallOfFame = None,
    pop_archive: list = None,
    verbose=True,
):
    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals"] + (stats.fields if stats else [])

    from deap import creator
    from deap.base import Fitness

    # creator.create("FitnessMin", Fitness, weights=(-1.0,))
    from representation.factorgp import NonDelayFactorGP

    multiPopulation = {
        i
        / 10: [
            NonDelayFactorGP(toolbox.expr(constant_factor=i / 10))
            for _ in range(len(population) // 10)
        ]
        for i in range(0, 11)
    }

    # Evaluate the individuals with an invalid fitness under training set
    population = []
    for pop in multiPopulation.values():
        for ind in pop:
            ind.fitness = creator.FitnessMin()
        population += pop
    # update training data set each generation
    evaluate = partial(toolbox.evaluate, batch_provider=batch_provider)
    fitnesses = toolbox.map(evaluate, population)
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit
    # Add current pop into pop_archive
    pop_archive.append([toolbox.clone(ind) for ind in population])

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
    logbook.record(gen=0, nevals=len(population), **record)
    if verbose:
        print(logbook.stream)

    # Begin the generational process
    for gen in range(1, ngen + 1):
        # update training data set each generation
        batch_provider.rotate_batch()
        for pop in multiPopulation.values():
            # Select the next generation individuals
            offspring = toolbox.select(pop, len(pop) - n_elite)
            # Vary the pool of individuals
            offspring = varOr(offspring, toolbox, cxpb, mutpb)
            offspring += load_elites(pop, n_elite)

            fitnesses = toolbox.map(evaluate, offspring)
            for ind, fit in zip(offspring, fitnesses):
                ind.fitness.values = fit

            # Replace the current population by the offspring
            pop[:] = offspring

        population = [ind for pop in multiPopulation.values() for ind in pop]
        pop_archive.append(population)
        # Update the hall of fame with the generated individuals
        if halloffame is not None:
            halloffame.update(population)

        best_ind_record = {}
        best_ind_record["training_fitness"] = halloffame[0].fitness.values[0]
        best_ind_record["tree"] = str(halloffame[0])
        # Append the current generation statistics to the logbook
        record = stats.compile(population) if stats else {}
        # Add other records to logbook
        record["generation_best"] = best_ind_record

        logbook.record(gen=gen, nevals=len(population), **record)
        if verbose:
            print(logbook.stream)

    return population, logbook


def varOrTransfer(
    mutipopulation: dict[float, list],
    pop_key: int,
    n: int,
    toolbox,
    cxpb: float,
    mutpb: float,
    tr: float,
) -> list:
    """Generate a new population from the current subpopulation using the genetic operators.
    Elite individuals are preserved in the new population.


    Args:
        mutipopulation (dict[float, list]): _description_
        k (int): which subpopulation to evolve
        toolbox (_type_): _description_
        cxpb (float): _description_
        mutpb (float): _description_
        tr (float): _description_

    Returns:
        list: _description_
    """
    assert (cxpb + mutpb) <= 1.0, (
        "The sum of the crossover, mutation and reproduction probabilities must be smaller "
        "or equal to 1.0."
    )

    from deap.tools.selection import selTournament

    other_pop_keys = [i / 10 for i in range(0, 11) if i != pop_key]

    offspring = []
    while len(offspring) < n:
        op_choice = random.random()
        # pick the first individual from the subpop
        parent_1 = toolbox.clone(
            selTournament(mutipopulation[pop_key], 1, tournsize=7)[0]
        )
        if op_choice < cxpb:
            # Apply crossover
            cx_choice = random.random()
            if cx_choice <= tr:
                # transfer crossover
                # pick a individual from other subpop
                another_k = random.choice(other_pop_keys)
                parent_2 = toolbox.clone(
                    selTournament(mutipopulation[another_k], 1, tournsize=7)[0]
                )
            else:
                # standard crossover
                parent_2 = toolbox.select(mutipopulation[pop_key], 1, tournsize=7)[0]
            offspring.append(
                toolbox.mate(parent_1, parent_2)[0]
            )  # return two offspring but only accept the one with the same non-delay factor

        elif op_choice < cxpb + mutpb:
            # Apply mutation
            offspring += toolbox.mutate(parent_1)
        else:
            # Apply reproduction
            offspring.append(toolbox.clone(parent_1))

    return offspring


def evolve(multiPopulation, pop_key, toolbox, cxpb, mutpb, n_elite, tr: float) -> list:
    offspring = []
    offspring += load_elites(multiPopulation[pop_key], n_elite)
    offspring += varOrTransfer(
        multiPopulation,
        pop_key,
        len(multiPopulation[pop_key]) - n_elite,
        toolbox,
        cxpb,
        mutpb,
        tr,
    )
    return offspring


def TransferMultiPopulationGP(
    population: Iterable,
    toolbox: base.Toolbox,
    cxpb: float,
    mutpb: float,
    n_elite: int,
    ngen: int,
    batch_provider: dynamicRCPSP.problem.scenario_manager.BatchProvider,
    stats: tools.Statistics = None,
    halloffame: tools.HallOfFame = None,
    pop_archive: list = None,
    verbose=True,
):
    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals"] + (stats.fields if stats else [])

    from deap import creator
    from deap.base import Fitness

    # creator.create("FitnessMin", Fitness, weights=(-1.0,))
    from representation.factorgp import NonDelayFactorGP

    multiPopulation = {
        i
        / 10: [
            NonDelayFactorGP(toolbox.expr(constant_factor=i / 10))
            for _ in range(len(population) // 10)
        ]
        for i in range(0, 11)
    }

    # Evaluate the individuals with an invalid fitness under training set
    population = []
    for subpop in multiPopulation.values():
        for ind in subpop:
            ind.fitness = creator.FitnessMin()
        population += subpop
    # update training data set each generation
    evaluate = partial(toolbox.evaluate, batch_provider=batch_provider)
    fitnesses = toolbox.map(evaluate, population)
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit
    # Add current pop into pop_archive
    pop_archive.append([toolbox.clone(ind) for ind in population])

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
    logbook.record(gen=0, nevals=len(population), **record)
    if verbose:
        print(logbook.stream)

    # Begin the generational process
    for gen in range(1, ngen + 1):
        # update training data set each generation
        batch_provider.rotate_batch()
        for pop_key in multiPopulation.keys():
            offspring = evolve(
                multiPopulation, pop_key, toolbox, cxpb, mutpb, n_elite, 0.6
            )

            fitnesses = toolbox.map(evaluate, offspring)
            for ind, fit in zip(offspring, fitnesses):
                ind.fitness.values = fit

            # Replace the current population by the offspring
            subpop[:] = offspring

        population = [ind for pop in multiPopulation.values() for ind in pop]
        pop_archive.append(population)
        # Update the hall of fame with the generated individuals
        if halloffame is not None:
            halloffame.update(population)

        best_ind_record = {}
        best_ind_record["training_fitness"] = halloffame[0].fitness.values[0]
        best_ind_record["tree"] = str(halloffame[0])
        # Append the current generation statistics to the logbook
        record = stats.compile(population) if stats else {}
        # Add other records to logbook
        record["generation_best"] = best_ind_record

        logbook.record(gen=gen, nevals=len(population), **record)
        if verbose:
            print(logbook.stream)

    return population, logbook



def CoVarOr(population, toolbox, cxpb: float, mutpb: float, expr_mut, pset):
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
            (offspring[cur],) = toolbox.mutate(offspring[cur],expr=expr_mut,pset=pset)
            del offspring[cur].fitness.values
            cur += 1
        else:  # Apply reproduction
            cur += 1

    return offspring


def coevolution(
    population: Iterable,
    toolbox: base.Toolbox,
    cxpb: float,
    mutpb: float,
    n_elite: int,
    ngen: int,
    batch_provider: dynamicRCPSP.problem.scenario_manager.BatchProvider,
    stats: tools.Statistics = None,
    halloffame: tools.HallOfFame = None,
    pop_archive: list = None,
    verbose=True,
):
    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals"] + (stats.fields if stats else [])
    # Randomly select individuals from the population as the context vector
    context_vector = {
        'ordering': tools.selRandom(population['ordering'], 1)[0] ,
        'selection':tools.selRandom(population['selection'], 1)[0],
    }


    # 评估ordering种群的适应度，用context_vector['selection']作为选择算子
    evaluate = partial(toolbox.or_evaluate, batch_provider=batch_provider, selection_individual=context_vector['selection'])
    fitnesses = toolbox.map(evaluate, population['ordering'])
    for ind, fit in zip(population['ordering'],fitnesses):
        ind.fitness.values = fit

    # 评估selection种群的适应度，用context_vector['ordering']作为排序算子
    evaluate = partial(toolbox.sel_evaluate, batch_provider=batch_provider, ordering_individual=context_vector['ordering'])
    fitnesses = toolbox.map(evaluate, population['selection'])
    for ind, fit in zip(population['selection'],fitnesses):
        ind.fitness.values = fit
    

    # 更新context vector，找出每个种群中适应度最好的个体
    context_vector['ordering'] = min(population['ordering'], key=lambda x: x.fitness.values[0])
    context_vector['selection'] = min(population['selection'], key=lambda x: x.fitness.values[0])
    # Add current pop into pop_archive
    logbook.chapters["population_archive"].extend(
        [
            {"gen": 0, "tree_type":"ordering","tree": str(ind), "training_fitness": ind.fitness.values[0]}
            for ind in population['ordering']
        ]
    )
    logbook.chapters["population_archive"].extend(
        [
            {"gen": 0, "tree_type":"selection", "tree": str(ind), "training_fitness": ind.fitness.values[0]}
            for ind in population['selection']
        ]
    )
    record = {}
    record['ordering'] = stats.compile(population['ordering']) 
    record['selection'] = stats.compile(population['selection'])
    # Add other records to logbook
    record["generation_best"] = {
        'ordering': str(context_vector['ordering']),
        'selection': str(context_vector['selection'])
    }
    # Write record to logbook
    logbook.record(gen=0, **record)
    if verbose:
        print(logbook.stream)

    offspring:dict = {}
    # Begin the generational process
    for gen in range(1, ngen + 1):
        # Evolve ordering population
        offspring['ordering'] = toolbox.select(population["ordering"], len(population["ordering"]) - n_elite)
        offspring["ordering"] = CoVarOr(offspring['ordering'], toolbox, cxpb, mutpb, toolbox.expr_mut['ordering'], toolbox.pset['ordering'])
        offspring["ordering"] += load_elites(population["ordering"], n_elite)

        # Evolve selection population
        offspring['selection'] = toolbox.select(population["selection"], len(population['selection']) - n_elite)
        offspring['selection'] = CoVarOr(offspring['selection'], toolbox, cxpb, mutpb, toolbox.expr_mut['selection'], toolbox.pset['selection'])
        offspring["selection"] += load_elites(population["selection"], n_elite)

        # update training data set each generation
        batch_provider.rotate_batch()

        # 评估ordering种群的适应度，用context_vector['selection']作为选择算子
        evaluate = partial(toolbox.or_evaluate, batch_provider=batch_provider, selection_individual=context_vector['selection'])
        fitnesses = toolbox.map(evaluate, offspring['ordering'])
        for ind, fit in zip(offspring['ordering'],fitnesses):
            ind.fitness.values = fit

        # 评估selection种群的适应度，用context_vector['ordering']作为排序算子
        evaluate = partial(toolbox.sel_evaluate, batch_provider=batch_provider, ordering_individual=context_vector['ordering'])
        fitnesses = toolbox.map(evaluate, offspring['selection'])
        for ind, fit in zip(offspring['selection'],fitnesses):
            ind.fitness.values = fit


        # 更新context vector，找出每个种群中适应度最好的个体
        context_vector['ordering'] = min(offspring['ordering'], key=lambda x: x.fitness.values[0])
        context_vector['selection'] = min(offspring['selection'], key=lambda x: x.fitness.values[0])

        # Replace the current population by the offspring
        population['ordering'][:] = offspring["ordering"]
        population['selection'][:] = offspring["selection"]

        # Add current pop into pop_archive
        logbook.chapters["population_archive"].extend(
            [
                {"gen": gen, "tree": str(ind), "training_fitness": ind.fitness.values[0], 'tree_type': 'ordering'}
                for ind in population['ordering']
            ]
        )
        logbook.chapters["population_archive"].extend(
            [
                {"gen": gen, "tree": str(ind), "training_fitness": ind.fitness.values[0], 'tree_type': 'selection'}
                for ind in population['selection']
            ]
        )
        record ={}
        record['ordering'] = stats.compile(population['ordering']) 
        record['selection'] = stats.compile(population['selection'])
        # Add other records to logbook
        record["generation_best"] = {
            'ordering': str(context_vector['ordering']),
            'selection': str(context_vector['selection'])
        }
        logbook.record(gen=gen, **record)
        if verbose:
            print(logbook.stream)

    return context_vector, logbook


from dynamicRCPSP.simulator.dynamic_simulator_group import NearestNeighborSurrogateModel, PhenotypeScheme

def SurrogateBroodRecombinationGP(
    population: Iterable,
    toolbox: base.Toolbox,
    cxpb: float,
    mutpb: float,
    n_elite: int,
    pop_size: int,
    brood_recombination_scale: int, 
    ngen: int,
    batch_provider: dynamicRCPSP.problem.scenario_manager.BatchProvider,
    surrogate_model: 'NearestNeighborSurrogateModel',
    PCScheme: 'PhenotypeScheme', 
    stats: tools.Statistics = None,
    halloffame: tools.HallOfFame = None,
    pop_archive: list = None,
    checkpoint: Union[str, None] = None,
    verbose=True,
):
    import time
    logbook = tools.Logbook()
    logbook.header = ["gen"] + (stats.fields if stats else [])

    # Compute and assign the PC vector for the population
    start = time.time()
    decision_vectors = toolbox.map(PCScheme.generate_PC_vector, population)
    for ind, v in zip(population, decision_vectors):
        ind.decision_vector = v
    PC_generation_time = time.time() - start
    
    # Remove duplicates in the initial population
    start = time.time()
    before_removal_size = len(population)
    population = surrogate_model.remove_duplicates(population)
    after_removal_size = len(population)
    duplicate_removal_time = time.time() - start
    # update training data set each generation
    start = time.time()
    evaluate = partial(toolbox.evaluate, batch_provider=batch_provider)
    fitnesses = toolbox.map(evaluate, population)
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit
    evaluation_time = time.time() - start


    # Add current pop into pop_archive
    logbook.chapters["population_archive"].extend(
        [
            {"gen": 0, "tree": str(ind), "training_fitness": ind.fitness.values[0]}
            for ind in population
        ]
    )
    # Record duplicate removal info
    logbook.chapters["duplicate_removal_count"].extend(
        [{"gen": 0, "before":before_removal_size, "after": after_removal_size, "removed_duplicates": before_removal_size - after_removal_size}]
    )
    # Record time info
    logbook.chapters["time_record"].extend(
        [
            {
                "gen": 0,
                "variation_time": 0,
                "PC_generation_time": PC_generation_time,
                "duplicate_removal_time": duplicate_removal_time,
                "fitness_estimation_time": 0,
                "full_evaluation_time": evaluation_time,
            }
        ]
    )

    # Update hall of fame and do the validation test
    if halloffame is not None:
        halloffame.update(population)
    
    best_ind_record = {}
    best_ind_record["training_fitness"] = halloffame[0].fitness.values[0]
    best_ind_record["tree"] = str(halloffame[0])

    record = stats.compile(population) if stats else {}
    # Add other records to logbook
    record["generation_best"] = best_ind_record
    # Write record to logbook
    logbook.record(gen=0, **record)
    if verbose:
        print(logbook.stream)

    # Begin the generational process
    for gen in range(1, ngen + 1):
        start = time.time()
        # Select the next generation individuals
        offspring = toolbox.select(population, int(brood_recombination_scale * pop_size - n_elite))
        # Vary the pool of individuals
        offspring = varOr(offspring, toolbox, cxpb, mutpb)
        offspring += load_elites(population, n_elite)
        variation_time = time.time() - start
        # Compute and assign the PC vector for the offspring
        start = time.time()
        decision_vectors = toolbox.map(PCScheme.generate_PC_vector, offspring)
        for ind, v in zip(offspring, decision_vectors):
            ind.decision_vector = v
        PC_generation_time = time.time() - start
        print(f"Time taken to compute PC vectors for offspring: {PC_generation_time} seconds")
        # Remove duplicates in the offspring using the surrogate model
        start = time.time()
        before_offspring_size = len(offspring)
        offspring = surrogate_model.remove_duplicates(offspring)
        after_offspring_size = len(offspring)
        print(f"Removed {before_offspring_size - after_offspring_size} duplicates in offspring")
        duplicate_removal_time = time.time() - start
        print(f"Time taken to remove duplicates in offspring: {duplicate_removal_time} seconds")
        start = time.time()
        # Update surrogate model with current population
        surrogate_model.fit(population)
        # Estimate fitness using the surrogate model
        estimated_fitnesses = map(surrogate_model.predict_fitness_from_a_GPIndividual, offspring)
        for ind, fit in zip(offspring, estimated_fitnesses):
            ind.fitness.values = fit
        fitnes_estimation_time = time.time() - start
        print(f"Time taken to estimate fitness using surrogate model: {fitnes_estimation_time} seconds")
        # Select the best individuals from the offspring to form the new population
        offspring = toolbox.selBest(offspring, pop_size)

        # change random seed each generation
        batch_provider.rotate_batch()
        # Full fitness evaluation
        start = time.time()
        fitnesses = toolbox.map(evaluate, offspring)
        for ind, fit in zip(offspring, fitnesses):
            ind.fitness.values = fit
        evaluation_time = time.time() - start
        print(f"Time taken to fully evaluate offspring: {evaluation_time} seconds")

        # Update the hall of fame with the generated individuals
        if halloffame is not None:
            halloffame.update(offspring)
        # if validation set is specified, run the validation test
        best_ind_record = {}
        best_ind_record["training_fitness"] = halloffame[0].fitness.values[0]
        best_ind_record["tree"] = str(halloffame[0])
        
        # Replace the current population by the offspring
        population[:] = offspring
        # Add current pop into pop_archive
        logbook.chapters["population_archive"].extend(
            [
                {"gen": gen, "tree": str(ind), "training_fitness": ind.fitness.values[0]}
                for ind in population
            ]
        )
        logbook.chapters["time_record"].extend(
            [
                {
                    "gen": gen,
                    "variation_time": variation_time,
                    "PC_generation_time": PC_generation_time,
                    "duplicate_removal_time": duplicate_removal_time,
                    "fitness_estimation_time": fitnes_estimation_time,
                    "full_evaluation_time": evaluation_time,
                }
            ]
        )
        logbook.chapters["duplicate_removal_count"].extend(
        [{"gen": gen, "before":before_offspring_size, "after": after_offspring_size, "removed_duplicates": before_offspring_size - after_offspring_size}]
    )

        # Append the current generation statistics to the logbook
        record = stats.compile(population) if stats else {}
        # Add other records to logbook
        record["generation_best"] = best_ind_record

        logbook.record(gen=gen, **record)
        if verbose:
            print(logbook.stream)
        if checkpoint:
            with open(checkpoint, "wb") as f:
                pickle.dump((logbook), f)

    return population, logbook