"""
Test decision vector generation and usage in dynamic RCPSP.
"""

import os
import json
import deap
from deap.base import Fitness
from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
from dynamicRCPSP.evaluator import single_evaluate_heuristic_multi_tree
from dynamicRCPSP.algorithms.helper import GPHelper
from functools import partial
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from dynamicRCPSP.simulator.dynamic_simulator_group import (BinaryScheme, DecisionSituationType,
    PhenotypeSchemeCombination, PriorityValueScheme, RankScheme)

import random

from dynamicRCPSP.problem.rcpsp_parser import parse_file

# load instance and sampled duration
instance_files: list[str] = [
    # "discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/R4-1/HL/1/Pat1.rcp.emm"
    # "discrete_optimization_data/sm/self_defined/J100/R4-0.5/ML/1/Pat1.rcp.emm"
    # "discrete_optimization_data/sm/self_defined/J100/R4-0.5/ML/1/Pat1.rcp.emm"
    # "discrete_optimization_data/mm/MMLIB/MMLIB50/J501_1.mm"
    "discrete_optimization_data/mm/MMLIB/group_dataset/J30/R4-1/HL/1/Pat1.rcp.emm"
]


# KGGP-max
cfg = OmegaConf.load(r"dynamicRCPSP/config/GGP.yaml")
OmegaConf.set_struct(cfg, False)
cfg.gp.update(cfg.gp.parameters_group[cfg.gp.mode])
helper = GPHelper(**cfg)
pset = helper.pset
compile_func = partial(deap.gp.compile, pset=helper.pset)

GP1_str = {
    "ordering": "LF_d",
    "selection": "g_task_duration",
}
GP2_str = {
    "ordering": "LS_d",
    "selection": "g_task_duration",
}
GP_str3 = {'selection': 'abs(mul(div(mul(min(g_max_RRem_d, g_ES_d), mul(g_opt_task_duration, avg_ResCap_d)), div(add(g_max_RRem_d, g_LS_d), min(min_ResCap_d, g_min_RRem_d))), div(mul(neg(g_TSC), add(g_ES_d, g_PC)), sub(neg(g_EF_d), abs(g_GRD)))))', 
           'ordering': 'mul(mul(min(sub(TPC, slack), min(max_RReq, EF_d)), neg(neg(ES_d))), div(sub(max(slack, GRPW), neg(RR)), div(add(avg_RRem_d, TSC), min(LS_d, slack))))'}

GP_ind = MultiPrimitiveTree.from_string(
    GP1_str,
    pset,
)
helper.simulator.decision_situations.load_from_file(
    "discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/J200M3/R12-1/HL/HL-decision_situations-55.pkl"
)
# single_evaluate_heuristic_multi_tree(
#     GP_ind,
#     parse_file(instance_files[0]),
#     duration_sample=None,
#     compile_func=compile_func,
#     simulator=helper.simulator,
#     record_decision_situations=True,
# )

# helper.simulator.decision_situations.save_to_file("test_decision_situations.pkl")
#####################
scheme = PhenotypeSchemeCombination(
    helper.simulator,
    compile_func,
    PCVectorFormat='SEPERATE_BY_TYPE_COMBINED_BY_SITUATION',
    **{
        "activity_ordering": RankScheme(
            helper.simulator.decision_situations[DecisionSituationType.ORDERING]
        ),
        "group_selection": RankScheme(
            helper.simulator.decision_situations[DecisionSituationType.GROUP_SELECTION]
        ),
    },
)
# scheme = PhenotypeSchemeCombination(
#     helper.simulator,
#     compile_func,
#     concate_vector=True,
#     **{
#         "activity_ordering": BinaryScheme(
#             helper.simulator.decision_situations[DecisionSituationType.ORDERING]
#         ),
#         "group_selection": BinaryScheme(
#             helper.simulator.decision_situations[DecisionSituationType.GROUP_SELECTION]
#         ),
#     }
# )
# scheme = BinaryScheme(
#     helper.simulator.decision_situations[DecisionSituationType.ORDERING])
GP_ind1 = MultiPrimitiveTree.from_string(
    GP1_str,
    pset,
)


GP_ind2 = MultiPrimitiveTree.from_string(
    GP2_str,
    pset,
)
GP_ind3 = MultiPrimitiveTree.from_string(
    GP_str3,
    pset,
)
scheme.assign_PC_vector_for_individuals([GP_ind3])
scheme.assign_PC_vector_for_individuals([GP_ind1, GP_ind2])
# print(GP_ind1.decision_vector==GP_ind2.decision_vector)  # True

from dynamicRCPSP.simulator.dynamic_simulator_group import NearestNeighborSurrogateModel

import time
from dynamicRCPSP.problem.scenario_manager import ScenarioManager
start_time = time.time()
model = NearestNeighborSurrogateModel(distance_name="pearson", fast=False)
Fitness.weights = (-1.0,)
GP_ind1.fitness = Fitness((9999,))
GP_ind2.fitness = Fitness((8888,))
model.fit([GP_ind1, GP_ind2])
predicted_value = model.predict_fitness_from_a_GPIndividual(GP_ind2)
end_time = time.time()
print(f"Prediction took {end_time - start_time:.4f} seconds.")
print(len(model.remove_duplicates([GP_ind1, GP_ind2, GP_ind1])))
