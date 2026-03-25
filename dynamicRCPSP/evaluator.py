
from functools import partial
import os

from dynamicRCPSP.problem.scenario_manager import (
    BatchProvider,
)
from dynamicRCPSP.simulator.dynamic_simulator import DynamicSimulator

if __debug__:
    from dynamicRCPSP.utils.logger import get_simulation_logger
    logger = get_simulation_logger()


def batch_evaluate_heuristic(
    individual,
    batch_provider: BatchProvider,
    compile_func: callable,
    simulator: DynamicSimulator,
    normailized=False,
    solution_to_file=False,
):
    # 求解单个scenario下的一个individual，并且每代所用的scenario的随机时间是不同的
    heuristics = partial(
        simulator.choose,
        priority_func=compile_func(individual.tree),
        mode_func=None,
        priority_extre="min",
        mode_extre="min",
    )
    non_delay_factor = individual.factor
    makespans = []
    if __debug__:
        logger.info("=====================================")
        logger.info(f"Individual: {individual}")
    for instance, duration_sample in batch_provider.get_bach():
        makespan= simulator.buildSolution(
            instance,
            heuristics,
            non_delay_factor,
            duration_sample,
            return_solution=False,
        )
        if normailized:
            makespans.append((makespan - instance.cpm_esd) / instance.cpm_esd)
        else:
            makespans.append(makespan)
    avg_makespan = sum(makespans) / len(makespans)
    return (avg_makespan,)


def batch_evaluate_heuristic_reuse(
    individual,
    batch_provider: BatchProvider,
    simulator: DynamicSimulator,
    compile_func: callable,
    terminal_mapping: dict,
    normailized=False,
    solution_to_file=False,
):
    """
    将函数用于reuseGP算法
    individual中的tree原本是用作单一activity的评估
    我们将tree中的部分terminal换成group版的terminal，用于group的评估
    最终编译两个func，分别用于order_func和priority_func
    """
    # 将individual.tree中的terminal的映射与替换
    from copy import copy
    group_priority_individual = copy(individual.tree)
    for idx in range(len(group_priority_individual)):
        if group_priority_individual[idx].name in terminal_mapping:
            group_priority_individual[idx] = terminal_mapping[group_priority_individual[idx].name]

    # 求解单个scenario下的一个individual，并且每代所用的scenario的随机时间是不同的
    activity_subset_selection_heuristics = partial(
        simulator.activity_subset_selection_handler,
        order_func=compile_func(individual['ordering']),
        mode_func=None,
        priority_extre="min",
        mode_extre="min"
    )
    activity_group_selection_heuristics = partial(
        simulator.activity_group_selection_handler,
        priority_func=compile_func(individual['selection']),
        mode_func=None,
        priority_extre="min",
        mode_extre="min"
    )

    non_delay_factor = 0
    makespans = []
    if __debug__:
        logger.info("=====================================")
        logger.info(f"Individual: {individual}")
    for instance, duration_sample in batch_provider.get_bach():
        makespan= simulator.buildSolution(
            instance,
            activity_subset_selection_heuristics,
            activity_group_selection_heuristics,
            non_delay_factor,
            duration_sample,
            return_solution=False,
        )
        if normailized:
            makespans.append((makespan - instance.cpm_esd) / instance.cpm_esd)
        else:
            makespans.append(makespan)
    avg_makespan = sum(makespans) / len(makespans)
    return (avg_makespan,)

def batch_evaluate_heuristic_multi_tree(
    individual,
    batch_provider: BatchProvider,
    compile_func: callable,
    simulator: DynamicSimulator,
    normailized=False,
    solution_to_file=False,
):
    # 求解单个scenario下的一个individual，并且每代所用的scenario的随机时间是不同的
    activity_subset_selection_heuristics = partial(
        simulator.activity_subset_selection_handler,
        order_func=compile_func(individual['ordering']),
        return_details = False
    )
    activity_group_selection_heuristics = partial(
        simulator.activity_group_selection_handler,
        priority_func=compile_func(individual['selection']),
        priority_extre="min",
        return_details = False
    )
    non_delay_factor = 0
    makespans = []
    if __debug__:
        logger.info("=====================================")
        logger.info(f"Individual: {individual}")
    for instance, duration_sample in batch_provider.get_bach():
        makespan= simulator.buildSolution(
            instance,
            activity_subset_selection_heuristics,
            activity_group_selection_heuristics,
            non_delay_factor,
            duration_sample,
            return_solution=False,
        )
        if normailized:
            makespans.append((makespan - instance.cpm_esd) / instance.cpm_esd)
        else:
            makespans.append(makespan)
    avg_makespan = sum(makespans) / len(makespans)
    return (avg_makespan,)


def single_evaluate_heuristic_multi_tree(
    individual,
    instance,
    duration_sample,
    compile_func: callable,
    simulator: DynamicSimulator,
    solution_to_file=False,
    log_dir=None,
    record_decision_situations = False
):
    # 求解单个scenario下的一个individual，并且每代所用的scenario的随机时间是不同的
    activity_subset_selection_heuristics = partial(
        simulator.activity_subset_selection_handler,
        order_func=compile_func(individual['ordering']),
        return_details = record_decision_situations
    )
    activity_group_selection_heuristics = partial(
        simulator.activity_group_selection_handler,
        priority_func=compile_func(individual['selection']),
        priority_extre="min",
        return_details = record_decision_situations
    )
    non_delay_factor = 0
    if __debug__:
        logger.info("=====================================")
        logger.info(f"Individual: {individual}")
    makespan, solution = simulator.buildSolution(
        instance,
        activity_subset_selection_heuristics,
        activity_group_selection_heuristics,
        non_delay_factor,
        duration_sample,
        return_solution=True,
        logdir=log_dir,
        record_decision_situations=record_decision_situations,
    )
    if solution_to_file:
        solution.write_file(f"{os.path.basename(instance.file_path)}.sol")
    return makespan, solution


def batch_evaluate_heuristic_ordering(
    ordering_individual,
    selection_individual,
    batch_provider: BatchProvider,
    compile_func: callable,
    simulator: DynamicSimulator,
    normailized=False,
    solution_to_file=False,
):
    # 求解单个scenario下的一个individual，并且每代所用的scenario的随机时间是不同的
    heuristics = partial(
        simulator.choose,
        priority_func=compile_func(selection_individual),
        order_func=compile_func(ordering_individual),
        mode_func=None,
        priority_extre="min",
        mode_extre="min",
    )
    non_delay_factor = 0
    makespans = []
    if __debug__:
        logger.info("=====================================")
        logger.info(f"Ordering Individual: {ordering_individual}, Selection Individual: {selection_individual}")
    for instance, duration_sample in batch_provider.get_bach():
        makespan= simulator.buildSolution(
            instance,
            heuristics,
            non_delay_factor,
            duration_sample,
            return_solution=False,
        )
        if normailized:
            makespans.append((makespan - instance.cpm_esd) / instance.cpm_esd)
        else:
            makespans.append(makespan)
    avg_makespan = sum(makespans) / len(makespans)
    return (avg_makespan,)

def batch_evaluate_heuristic_selection(
    selection_individual,
    ordering_individual,
    batch_provider: BatchProvider,
    compile_func: callable,
    simulator: DynamicSimulator,
    normailized=False,
    solution_to_file=False,
):
    # 求解单个scenario下的一个individual，并且每代所用的scenario的随机时间是不同的
    heuristics = partial(
        simulator.choose,
        priority_func=compile_func(selection_individual),
        order_func=compile_func(ordering_individual),
        mode_func=None,
        priority_extre="min",
        mode_extre="min",
    )
    non_delay_factor = 0
    makespans = []
    if __debug__:
        logger.info("=====================================")
        logger.info(f"Ordering Individual: {ordering_individual}, Selection Individual: {selection_individual}")
    for instance, duration_sample in batch_provider.get_bach():
        makespan= simulator.buildSolution(
            instance,
            heuristics,
            non_delay_factor,
            duration_sample,
            return_solution=False,
        )
        if normailized:
            makespans.append((makespan - instance.cpm_esd) / instance.cpm_esd)
        else:
            makespans.append(makespan)
    avg_makespan = sum(makespans) / len(makespans)
    return (avg_makespan,)


def single_evaluate_heuristic(
    individual,
    instance,
    duration_sample,
    compile_func: callable,
    simulator: DynamicSimulator,
    solution_to_file=False,
):
    """
    Evaluate the individual on a single instance
    Solution is returned for further analysis
    """
    heuristics = partial(
        simulator.choose,
        priority_func=compile_func(individual.tree),
        mode_func=None,
        priority_extre="min",
        mode_extre="min",
    )
    non_delay_factor = individual.factor
    makespan, solution = simulator.buildSolution(
        instance,
        heuristics,
        non_delay_factor,
        duration_sample,
        return_solution=True
    )

    if solution_to_file:
        solution.write_file(f"{os.path.basename(instance.file_path)}.sol")
    return makespan, solution
