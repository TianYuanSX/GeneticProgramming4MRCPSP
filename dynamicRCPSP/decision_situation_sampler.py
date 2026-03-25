"""
Generate decision situations during simulations
and store them for later use.
"""

# import necessary modules
import deap
import random
from functools import partial

from omegaconf import OmegaConf

from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
from dynamicRCPSP.evaluator import single_evaluate_heuristic_multi_tree
from dynamicRCPSP.algorithms.helper import GPHelper
from dynamicRCPSP.simulator.dynamic_simulator_group import (DecisionSituationType)
from dynamicRCPSP.problem.scenario_manager import TrainingBatchProvider


random.seed(0)

DATASET_DIR = r"discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/J200M3/R12-1"

ORDERING_STRENGTH = 'LL'
# Criteria 
CRITERIA: dict = {
    DecisionSituationType.ORDERING: 10,
    DecisionSituationType.GROUP_SELECTION: 10,
}
# Number of decision situations to sample per instance
NUM_SITUATIONS_PER_TYPE_PER_INSTANCE:int = 2


# Initialize GP primitive set
# KGGP-max
cfg = OmegaConf.load(r"dynamicRCPSP/config/GGP.yaml")
OmegaConf.set_struct(cfg, False)
cfg.gp.update(cfg.gp.parameters_group[cfg.gp.mode])
helper = GPHelper(**cfg)
pset = helper.pset
compile_func = partial(deap.gp.compile, pset=helper.pset)

GP_str = {
    "ordering": "LF_d",
    "selection": "g_task_duration",
}
GP_ind = MultiPrimitiveTree.from_string(
    GP_str,
    pset,
)
# Load instances
training_set_provider = TrainingBatchProvider(
    DATASET_DIR,
    ORDERING_STRENGTH,
    "Uniform",
    instance_start_index=1,
    instance_end_index=5,
)

# Solve instances and record decision situations
all_decision_situations = {
    DecisionSituationType.ORDERING: [],
    DecisionSituationType.GROUP_SELECTION: [],
}
for instance, _ in training_set_provider.get_bach():
    single_evaluate_heuristic_multi_tree(
        GP_ind,
        instance,
        duration_sample=None,
        compile_func=compile_func,
        simulator=helper.simulator,
        record_decision_situations=True,
    )
    # Filter out decision situations 
    for ds_type in DecisionSituationType:
        situations = helper.simulator.decision_situations[ds_type]
        # Filter by criteria
        criteria_value = CRITERIA[ds_type]
        if ds_type == DecisionSituationType.ORDERING:
            situations = [s for s in situations if s.eligible_size >= criteria_value]
        elif ds_type == DecisionSituationType.GROUP_SELECTION:
            situations = [s for s in situations if len(s.activity_groups) >= criteria_value]
        # Randomly sample decision situations
        sampled_situations = random.sample(
            situations,
            min(
                NUM_SITUATIONS_PER_TYPE_PER_INSTANCE,
                len(situations),
            ),
        )
        all_decision_situations[ds_type].extend(sampled_situations)
    # Clear simulator decision situations for next instance
    helper.simulator.decision_situations.clear()
# Save decision situations to file
helper.simulator.decision_situations.update(all_decision_situations)
helper.simulator.decision_situations.save_to_file(
    f"{ORDERING_STRENGTH}-decision_situations-1010.pkl"
)