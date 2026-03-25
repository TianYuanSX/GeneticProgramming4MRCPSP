def KneePointSelection(individuals):
    # sort the individuals by the fitness value
    individuals = sorted(individuals, key=lambda ind: ind.fitness.values[0])
    # the number of individuals with unique fitness values
    unique_fitness = len({ind.fitness.values[0] for ind in individuals})
    fitness_max = individuals[-1].fitness.values[0]
    fitness_min = individuals[0].fitness.values[0]
    k = (fitness_max - fitness_min) / (unique_fitness)
    max_distance = -1
    promising_individuals = []
    for i in range(len(individuals)):
        distance = individuals[i].fitness.values[0] - fitness_min - k * i
        if distance > max_distance:
            max_distance = distance
            promising_individuals.append(individuals[i])
    return promising_individuals