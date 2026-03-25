"""
Test decision vector generation and usage in dynamic RCPSP.
"""

import os
import json
import deap
from deap.base import Fitness
from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
from dynamicRCPSP.algorithms.helper import GPHelper
from functools import partial
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from dynamicRCPSP.simulator.dynamic_simulator_group import (BinaryScheme, DecisionSituationType,
    PhenotypeSchemeCombination)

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

#####################
scheme = PhenotypeSchemeCombination(
    helper.simulator,
    compile_func,
    PCVectorFormat='SEPERATE_BY_TYPE_COMBINED_BY_SITUATION',
    **{
        "activity_ordering": BinaryScheme(
            helper.simulator.decision_situations[DecisionSituationType.ORDERING]
        ),
        "group_selection": BinaryScheme(
            helper.simulator.decision_situations[DecisionSituationType.GROUP_SELECTION]
        ),
    },
)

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

Fitness.weights = (-1.0,)
GP_ind1.fitness = Fitness((9999,1))
GP_ind2.fitness = Fitness((8888,2))
GP_ind1.evaluated_gen=1
GP_ind2.evaluated_gen=1

from dynamicRCPSP.gp.mapelites import Grid

grid = Grid(max_items_per_bin=1)
grid.add_individuals([GP_ind1, GP_ind1])
grid.to_json('a.json')
new_grid = Grid.from_json('a.json')

result = json.load(open('/home/tianyuan1/code/discrete_optimization/results/mapelites-1010/R12-1/HL/0.json', 'r'))
new_grid=Grid.create_grid_from_dictionary(result['grid'], pset)
print()