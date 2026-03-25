#  Copyright (c) 2022 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

import logging
from copy import deepcopy
from enum import Enum
from typing import (
    Any,
    Dict,
    Hashable,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from discrete_optimization.generic_tools.do_problem import (
    EncodingRegister,
    ModeOptim,
    ObjectiveDoc,
    ObjectiveHandling,
    ObjectiveRegister,
    Problem,
    Solution,
    TupleFitness,
    TypeAttribute,
    TypeObjective,
)
from discrete_optimization.generic_tools.graph_api import Graph
from discrete_optimization.rcpsp.solver.cpm import CPM
from collections import namedtuple
from discrete_optimization.rcpsp.special_constraints import (
    SpecialConstraintsDescription,
)
from dynamicRCPSP.problem.rcpsp_solution import RCPSPSolution

logger = logging.getLogger(__name__)


class ScheduleGenerationScheme(Enum):
    SERIAL_SGS = 0
    PARALLEL_SGS = 1


class RCPSPModel(Problem):
    """

    Attributes:
        resources:
        non_renewable_resources:
        mode_details:
        successors:
        horizon:
        horizon_multiplier:
        tasks_list:
        source_task:
        sink_task:
        name_task:
        n_jobs (int):
        n_jobs_non_dummy (int):   excluding dummy activities Start (0) and End (n)
        special_constraints:
        do_special_constraints (bool):
        relax_the_start_at_end (bool): relax some conditions only if do_special_constraints
        fixed_permutation (Optional[List[int]]):
        fixed_modes (Optional[List[int]]):

    Args:
        resources: {resource_name: number_of_resource}
        non_renewable_resources: [resource_name3, resource_name4]
        mode_details:  {job_id: {mode_id: {resource_name1: number_of_resources_needed, resource_name2: ...}}   one key being "duration"
        successors:
        horizon:
        horizon_multiplier:
        tasks_list:  {task_id: list of successor task ids}
        source_task:
        sink_task:
        name_task:
        special_constraints:
        relax_the_start_at_end:
        fixed_permutation:
        fixed_modes:
        **kwargs:

    """

    sgs: ScheduleGenerationScheme

    def __init__(
        self,
        resources: Dict[str, Union[int, List[int]]],
        renewable_resources_list: List[str],
        non_renewable_resources_list: List[str],
        mode_details: Dict[Hashable, Dict[int, Dict[str, int]]],
        successors: Dict[Hashable, List[Hashable]],
        horizon: int,
        horizon_multiplier: int = 1,
        tasks_list: Optional[List[Hashable]] = None,
        source_task: Optional[Hashable] = None,
        sink_task: Optional[Hashable] = None,
        name_task: Optional[Dict[Hashable, str]] = None,
        calendar_details: Optional[Dict[str, List[List[int]]]] = None,
        special_constraints: Optional[SpecialConstraintsDescription] = None,
        relax_the_start_at_end: bool = True,
        fixed_permutation: Optional[List[int]] = None,
        fixed_modes: Optional[List[int]] = None,
        file_path: str = None,
        renewable_resource_only: bool = False,
        **kwargs: Any,
    ):
        self.file_path = file_path
        # Resource information
        self.resources = resources
        self.resources_list: list[str] = list(self.resources.keys())
        if renewable_resources_list is None:
            renewable_resources_list = [
                res for res in self.resources_list if res.startswith("R")
            ]
        else:
            self.renewable_resources_list = renewable_resources_list
        # If renewable_resource_only is True, we remove the non-renewable resources from the mode_details
        if renewable_resource_only:
            # remove the non-renewable resources in the resources
            self.resources_list = renewable_resources_list
            for res in non_renewable_resources_list:
                self.resources.pop(res)
            # remove the non-renewable resources in the mode_details
            for task_id, task in mode_details.items():
                for mode_id, mode in task.items():
                    for res in list(mode.keys()):
                        if res in non_renewable_resources_list:
                            mode.pop(res)
            self.non_renewable_resources_list = []
        else:
            if non_renewable_resources_list is None:
                non_renewable_resources_list = [
                    res for res in self.resources_list if res.startswith("N")
                ]
            else:
                self.non_renewable_resources_list = non_renewable_resources_list
        # Duration and resource usage information
        self.mode_details = mode_details
        self.mode_resources_matrix = self.convert_to_resource_matrix(
            self.mode_details, self.resources_list
        )
        self.mode_duration_matrix = self.convert_to_duration_matrix(self.mode_details)
        # Successors information
        self.successors = successors
        # Horizon information
        if horizon is None:
            self.horizon = sum(
                [
                    max(
                        [
                            self.mode_details[act][m]["duration"]
                            for m in self.mode_details[act]
                        ]
                    )
                    for act in self.mode_details
                ]
            )
        else:
            self.horizon = horizon
        self.horizon_multiplier = horizon_multiplier
        if calendar_details is not None:
            self.is_calendar = True
            self.calendar_details = calendar_details
        else:
            self.is_calendar = False
        # Task information
        if name_task is None:
            self.name_task = {x: str(x) for x in self.mode_details}
        else:
            self.name_task = name_task
        if tasks_list is None:
            self.tasks_list = list(self.mode_details.keys())
        else:
            self.tasks_list = tasks_list
        self.tasks_set = set(self.tasks_list)
        self.n_jobs = len(self.mode_details.keys())
        self.n_jobs_non_dummy = self.n_jobs - 2
        self.index_task = {self.tasks_list[i]: i for i in range(self.n_jobs)}
        if source_task is None:
            if all((isinstance(t, int) for t in self.tasks_list)):
                self.source_task = min(self.tasks_list)  # type: ignore
            else:
                raise ValueError(
                    "source_task cannot be None if tasks id given in tasks_list are not all integers."
                )
        else:
            self.source_task = source_task
        if sink_task is None:
            if all((isinstance(t, int) for t in self.tasks_list)):
                self.sink_task = max(self.tasks_list)  # type: ignore
            else:
                raise ValueError(
                    "sink_task cannot be None if tasks id given in tasks_list are not all integers."
                )
        else:
            self.sink_task = sink_task

        self.tasks_list_non_dummy = [
            t for t in self.tasks_list if t not in {self.source_task, self.sink_task}
        ]
        self.index_task_non_dummy = {
            self.tasks_list_non_dummy[i]: i for i in range(self.n_jobs_non_dummy)
        }
        self.max_number_of_mode = max(
            [len(self.mode_details[key1].keys()) for key1 in self.mode_details.keys()]
        )
        self.is_multimode = self.max_number_of_mode > 1

        if special_constraints is None:
            self.do_special_constraints = False
            self.special_constraints = SpecialConstraintsDescription()
        else:
            self.do_special_constraints = True
            self.special_constraints = special_constraints
            predecessors_dict: Dict[Hashable, List[Hashable]] = {
                task: [] for task in self.successors
            }
            for task in self.successors:
                for stask in self.successors[task]:
                    predecessors_dict[stask] += [task]
            for t1, t2 in self.special_constraints.start_at_end:
                if t2 not in self.successors[t1]:
                    self.successors[t1].append(t2)
            for t1, t2, off in self.special_constraints.start_at_end_plus_offset:
                if t2 not in self.successors[t1]:
                    self.successors[t1].append(t2)
            for t1, t2 in self.special_constraints.start_together:
                for predt1 in predecessors_dict[t1]:
                    if t2 not in self.successors[predt1]:
                        self.successors[predt1] += [t2]
                for predt2 in predecessors_dict[t2]:
                    if t1 not in self.successors[predt2]:
                        self.successors[predt2] += [t1]
        self.graph = self.compute_graph(compute_predecessors=True)
        self.predecessors = self.graph.predecessors_dict
        self.relax_the_start_at_end = relax_the_start_at_end
        self.fixed_permutation = fixed_permutation
        self.fixed_modes = fixed_modes
        self.cpm = None
        self.cpm_esd = None
        self.compute_static_attributes()

    def convert_to_resource_matrix(self, mode_details, resources_list):
        """Converts the mode details into a nested resource matrix.

        This method takes the mode details and resources list as input and converts the mode details into a nested resource matrix. The nested matrix is a dictionary where the keys are activity IDs and the values are dictionaries. Each inner dictionary represents a mode, where the keys are mode IDs and the values are numpy arrays representing the resource allocation for each resource in the resources list.

        Args:
            mode_details (dict): A dictionary containing the mode details. The keys are activity IDs and the values are dictionaries representing the modes. Each mode dictionary contains the resource allocation for each resource in the resources list.
            resources_list (list): A list of resources.

        Returns:
            dict: A nested resource matrix. The keys are activity IDs and the values are dictionaries representing the modes. Each mode dictionary contains the resource allocation for each resource in the resources list as numpy arrays.

        """
        nested_matrix = {}

        for activity_id, activity in mode_details.items():
            nested_matrix[activity_id] = {}
            for mode_id, mode in activity.items():
                nested_matrix[activity_id][mode_id] = np.array(
                    [mode[res] for res in resources_list]
                )

        return nested_matrix

    def convert_to_duration_matrix(self, mode_details) -> Dict[int, np.ndarray]:
        """将任务的执行模式的持续时间转换为以任务id为key，各个执行模式的持续时间为value的字典。

        Args:
            mode_details (Dict): 记录了各个任务的各个执行模式的持续时间和资源消耗的字典。

        Returns:
            Dictionary: 返回以任务id为key，各个执行模式的持续时间为value的字典。持续时间序列的类型为np.ndarray，其中第0为-1，在使用时请从1开始。
        """
        nested_matrix = {}

        for activity_id, activity in mode_details.items():
            nested_matrix[activity_id] = np.array(
                [mode["duration"] for mode in activity.values()], dtype=np.int_
            )

        return nested_matrix

    def is_rcpsp_multimode(self) -> bool:
        return self.is_multimode

    def is_varying_resource(self) -> bool:
        return self.is_calendar

    def is_preemptive(self) -> bool:
        return False

    def is_multiskill(self) -> bool:
        return False

    def includes_special_constraint(self) -> bool:
        return self.do_special_constraints

    def get_resource_names(self) -> List[str]:
        return self.resources_list

    def get_tasks_list(self) -> List[Hashable]:
        return self.tasks_list

    def get_resource_availability_array(self, res: str) -> List[int]:
        if self.is_varying_resource() and not isinstance(self.resources[res], int):
            return self.resources[res]  # type: ignore
        else:
            return self.horizon * [self.resources[res]]  # type: ignore

    def compute_graph(self, compute_predecessors: bool = False) -> Graph:
        nodes: List[Tuple[Hashable, Dict[str, Any]]] = [
            (
                n,
                {
                    str(mode): self.mode_details[n][mode]["duration"]
                    for mode in self.mode_details[n]
                },
            )
            for n in self.tasks_list
        ]
        edges: List[Tuple[Hashable, Hashable, Dict[str, Any]]] = []
        for n in self.successors:
            for succ in self.successors[n]:
                edges += [(n, succ, {})]
        return Graph(
            nodes, edges, compute_predecessors=compute_predecessors, undirected=False
        )

    def evaluate_from_encoding(
        self, int_vector: List[int], encoding_name: str
    ) -> Dict[str, float]:
        if encoding_name == "rcpsp_permutation":
            if self.fixed_modes is None:
                rcpsp_modes = [1 for i in range(self.n_jobs_non_dummy)]
            else:
                rcpsp_modes = self.fixed_modes
            rcpsp_sol = RCPSPSolution(
                problem=self, rcpsp_permutation=int_vector, rcpsp_modes=rcpsp_modes
            )
        elif encoding_name == "rcpsp_modes":
            if self.fixed_permutation is not None:
                rcpsp_sol = RCPSPSolution(
                    problem=self,
                    rcpsp_permutation=self.fixed_permutation,
                    rcpsp_modes=int_vector,
                )
            else:
                raise RuntimeError(
                    "Encoding rcpsp_modes possible "
                    "only if self.fixed_permutation is not None"
                )
        else:
            raise NotImplementedError(f"Encoding {encoding_name} not implemented")
        objectives = self.evaluate(rcpsp_sol)
        return objectives

    # type: ignore
    def evaluate(self, rcpsp_sol: RCPSPSolution) -> Dict[str, float]:
        obj_makespan, obj_mean_resource_reserve, penalty = self.evaluate_function(
            rcpsp_sol
        )
        return {
            "makespan": float(obj_makespan),
            "mean_resource_reserve": obj_mean_resource_reserve,
            "constraint_penalty": float(penalty),
        }

    def evaluate_mobj(self, rcpsp_sol: RCPSPSolution) -> TupleFitness:  # type: ignore
        return self.evaluate_mobj_from_dict(self.evaluate(rcpsp_sol))

    def evaluate_mobj_from_dict(self, dict_values: Dict[str, float]) -> TupleFitness:
        return TupleFitness(
            np.array([-dict_values["makespan"], dict_values["mean_resource_reserve"]]),
            2,
        )

    def build_mode_dict(
        self, rcpsp_modes_from_solution: Union[List[int], Dict[int, int]]
    ) -> Dict[Hashable, int]:
        if type(rcpsp_modes_from_solution) is list:
            modes_dict = {
                self.tasks_list_non_dummy[i]: rcpsp_modes_from_solution[i]
                for i in range(self.n_jobs_non_dummy)
            }
            modes_dict[self.source_task] = 1
            modes_dict[self.sink_task] = 1
            return modes_dict
        else:
            return rcpsp_modes_from_solution

    def build_mode_array(self, rcpsp_modes_from_solution: List[int]) -> List[int]:
        modes_dict = self.build_mode_dict(
            rcpsp_modes_from_solution=rcpsp_modes_from_solution
        )
        return [modes_dict[t] for t in self.tasks_list]

    def return_index_task(self, task: Hashable, offset: int = 0) -> int:
        return self.index_task[task] + offset

    def satisfy(self, rcpsp_sol: RCPSPSolution) -> bool:  # type: ignore
        if rcpsp_sol.rcpsp_schedule_feasible is False:
            logger.debug("Schedule flagged as infeasible when generated")
            return False

        if not len(rcpsp_sol.rcpsp_schedule) == self.n_jobs:
            logger.debug("Incomplete schedule. Only ")
            return False
        if type(rcpsp_sol.rcpsp_modes) is list:  # compatibility with old version
            modes_dict = self.build_mode_dict(
                rcpsp_modes_from_solution=rcpsp_sol.rcpsp_modes
            )
        else:
            modes_dict = rcpsp_sol.rcpsp_modes
        start_times = [
            rcpsp_sol.rcpsp_schedule[t]["start_time"] for t in rcpsp_sol.rcpsp_schedule
        ]
        if rcpsp_sol.rcpsp_actual_duration is None:
            actual_duration = np.array(
                [0]
                + [
                    self.mode_details[act][modes_dict[act]]["duration"]
                    for act in self.tasks_list
                ]
            )
            pass
        else:
            actual_duration = rcpsp_sol.rcpsp_actual_duration
        # Check for activity duration
        for act_id in rcpsp_sol.rcpsp_schedule:
            if (
                rcpsp_sol.rcpsp_schedule[act_id]["end_time"]
                - rcpsp_sol.rcpsp_schedule[act_id]["start_time"]
                != actual_duration[act_id]
            ):
                logger.debug(
                    f"Activity duration violation: act_id: {act_id} "
                    f"start: {rcpsp_sol.rcpsp_schedule[act_id]['start_time']} "
                    f"end: {rcpsp_sol.rcpsp_schedule[act_id]['end_time']} "
                    f"duration: {actual_duration[self.return_index_task(act_id)]}"
                )
                return False
        # Check for resource violation
        for t in start_times:
            resource_usage = {}
            for res in self.resources_list:
                resource_usage[res] = 0
            for act_id in rcpsp_sol.rcpsp_schedule:
                start = rcpsp_sol.rcpsp_schedule[act_id]["start_time"]
                end = rcpsp_sol.rcpsp_schedule[act_id]["end_time"]
                mode = modes_dict[act_id]
                for res in self.resources_list:
                    if start <= t < end:
                        resource_usage[res] += self.mode_details[act_id][mode].get(
                            res, 0
                        )
            for res in self.resources.keys():
                if resource_usage[res] > self.get_resource_available(res, t):
                    logger.debug(
                        [
                            act
                            for act in rcpsp_sol.rcpsp_schedule
                            if rcpsp_sol.rcpsp_schedule[act]["start_time"]
                            <= t
                            < rcpsp_sol.rcpsp_schedule[act]["end_time"]
                        ]
                    )
                    logger.debug(
                        f"Time step resource violation: time: {t} "
                        f"res {res} res_usage: {resource_usage[res]}"
                        f"res_avail: {self.resources[res]}"
                    )
                    return False
        # alternative method to check resource violation
        consumptions = self.compute_resource_consumption(rcpsp_sol)
        makespan = rcpsp_sol.rcpsp_schedule[self.sink_task]["end_time"]
        resource_availibility = np.tile(
            np.array(list(self.resources.values())).reshape(-1, 1), (1, makespan + 1)
        )
        if not np.all(consumptions <= resource_availibility):
            return False
        # Check for non-renewable resource violation
        for res in self.non_renewable_resources_list:
            usage = 0
            for act_id in rcpsp_sol.rcpsp_schedule:
                mode = modes_dict[act_id]
                usage += self.mode_details[act_id][mode][res]
                if usage > self.get_max_resource_capacity(res):
                    logger.debug(
                        f"Non-renewable resource violation: act_id: {act_id}"
                        f"res {res} res_usage: {usage} res_avail: {self.resources[res]}"
                    )
                    return False
        # Check precedences / successors
        for act_id in list(self.successors.keys()):
            for succ_id in self.successors[act_id]:
                start_succ = rcpsp_sol.rcpsp_schedule[succ_id]["start_time"]
                end_pred = rcpsp_sol.rcpsp_schedule[act_id]["end_time"]
                if start_succ < end_pred:
                    logger.debug(
                        f"Precedence relationship broken: {act_id} end at {end_pred} "
                        f"while {succ_id} start at {start_succ}"
                    )
                    return False

        return True

    def __str__(self) -> str:
        val = (
            "I'm a RCPSP model with "
            + str(self.n_jobs)
            + " tasks.."
            + " and ressources ="
            + str(self.resources_list)
        )
        return val

    def get_solution_type(self) -> Type[Solution]:
        return RCPSPSolution

    def get_attribute_register(self) -> EncodingRegister:
        dict_register = {
            "rcpsp_permutation": {
                "name": "rcpsp_permutation",
                "type": [TypeAttribute.PERMUTATION, TypeAttribute.PERMUTATION_RCPSP],
                "range": range(self.n_jobs_non_dummy),
                "n": self.n_jobs_non_dummy,
            }
        }
        max_number_modes = max([len(self.mode_details[x]) for x in self.mode_details])
        dict_register["rcpsp_modes"] = {
            "name": "rcpsp_modes",
            "type": [TypeAttribute.LIST_INTEGER],
            "n": self.n_jobs_non_dummy,
            "low": 1,  # integer.
            "up": max_number_modes,  # integer.
            "arity": max_number_modes,
        }
        mode_arity = [
            len(self.mode_details[task]) for task in self.tasks_list_non_dummy
        ]
        dict_register["rcpsp_modes_arity_fix"] = {
            "name": "rcpsp_modes",
            "type": [TypeAttribute.LIST_INTEGER_SPECIFIC_ARITY],
            "n": self.n_jobs_non_dummy,
            "low": 1,
            "up": mode_arity,
            "arities": mode_arity,
        }

        return EncodingRegister(dict_register)

    def get_objective_register(self) -> ObjectiveRegister:
        objective_handling = ObjectiveHandling.SINGLE
        dict_objective = {
            "makespan": ObjectiveDoc(type=TypeObjective.OBJECTIVE, default_weight=-1.0)
        }
        # "mean_resource_reserve": {"type": TypeObjective.OBJECTIVE, "default_weight": 1}}
        if self.do_special_constraints:
            objective_handling = ObjectiveHandling.AGGREGATE
            dict_objective["constraint_penalty"] = ObjectiveDoc(
                type=TypeObjective.PENALTY, default_weight=-100.0
            )
        return ObjectiveRegister(
            objective_sense=ModeOptim.MAXIMIZATION,
            objective_handling=objective_handling,
            dict_objective_to_doc=dict_objective,
        )

    def compute_resource_consumption(
        self, rcpsp_sol: RCPSPSolution
    ) -> npt.NDArray[np.int_]:
        modes_dict = self.build_mode_dict(rcpsp_sol.rcpsp_modes)
        makespan = rcpsp_sol.rcpsp_schedule[self.sink_task]["end_time"]
        consumptions = np.zeros((len(self.resources), makespan + 1), dtype=np.int_)
        for act_id in rcpsp_sol.rcpsp_schedule:
            for ir in range(len(self.resources)):
                consumptions[
                    ir,
                    rcpsp_sol.rcpsp_schedule[act_id]["start_time"]
                     : rcpsp_sol.rcpsp_schedule[act_id]["end_time"]
                    ,
                ] += self.mode_details[act_id][modes_dict[act_id]][
                    self.resources_list[ir]
                ]
        return consumptions

    def plot_ressource_view(self, rcpsp_sol: RCPSPSolution) -> plt.Figure:
        consumption = self.compute_resource_consumption(rcpsp_sol=rcpsp_sol)
        fig, ax = plt.subplots(nrows=len(self.resources_list), sharex=True)
        for i in range(len(self.resources_list)):
            ax[i].axhline(
                y=self.resources[self.resources_list[i]], label=self.resources_list[i]
            )
            ax[i].plot(consumption[i, :])
            ax[i].legend()
        return fig

    def plot_peak_resource_view(self):
        return self.plot_ressource_view(self.compute_cpm_solution())

    def compute_cpm_solution(self) -> RCPSPSolution:
        cpm, cpm_esd = self.compute_cpm()
        # convert cpm to a rcpsp solution
        rcpsp_schedule: Dict[int, Dict[str, int]] = {}
        for act_id, act_plan in cpm.items():
            rcpsp_schedule[act_id] = {
                "start_time": act_plan._ESD,
                "end_time": act_plan._EFD,
            }
        rcpsp_modes = {act_id: 1 for act_id in cpm}
        return RCPSPSolution(
            problem=self,
            rcpsp_schedule=rcpsp_schedule,
            rcpsp_modes=rcpsp_modes,
            rcpsp_permutation=None,
        )

    def copy(self) -> "RCPSPModel":
        model = RCPSPModel(
            resources=self.resources,
            non_renewable_resources_list=self.non_renewable_resources_list,
            renewable_resources_list=self.renewable_resources_list,
            tasks_list=self.tasks_list,
            source_task=self.source_task,
            sink_task=self.sink_task,
            mode_details=deepcopy(self.mode_details),
            successors=deepcopy(self.successors),
            horizon=self.horizon,
            horizon_multiplier=self.horizon_multiplier,
            name_task=self.name_task,
            mean_resource_reserve=self.costs.get("mean_resource_reserve", False),
            fixed_permutation=self.fixed_permutation,
            fixed_modes=self.fixed_modes,
            file_path=self.file_path,
        )

        return model

    def get_dummy_solution(self) -> RCPSPSolution:
        sol = RCPSPSolution(
            problem=self,
            rcpsp_permutation=list(range(self.n_jobs_non_dummy)),
            rcpsp_modes=[1 for i in range(self.n_jobs_non_dummy)],
        )
        return sol

    def get_resource_available(self, res: str, time: int) -> int:
        if self.is_calendar:
            return self.resources.get(res, [0])[time]  # type: ignore
        return self.resources.get(res, 0)  # type: ignore

    def get_max_resource_capacity(self, res: str) -> int:
        if self.is_calendar:
            return max(self.resources.get(res, [0]))  # type: ignore
        return self.resources.get(res, 0)  # type: ignore

    def set_fixed_attributes(self, encoding_str: str, sol: RCPSPSolution) -> None:
        att = self.get_attribute_register().dict_attribute_to_type[encoding_str]["name"]
        if att == "rcpsp_modes":
            self.set_fixed_modes(sol.rcpsp_modes)
        elif att == "rcpsp_permutation":
            self.set_fixed_permutation(sol.rcpsp_permutation)

    def set_fixed_modes(self, fixed_modes: List[int]) -> None:
        self.fixed_modes = fixed_modes

    def set_fixed_permutation(self, fixed_permutation: List[int]) -> None:
        self.fixed_permutation = fixed_permutation

    def compute_cpm(self):
        cpm_solver = CPM(self)
        path = cpm_solver.run_classic_cpm()
        cpm = cpm_solver.map_node
        cpm_esd = cpm[path[-1]]._ESD  # to normalize...
        return cpm, cpm_esd

    def compute_critical_path(self):
        """Compute the earliest start time and earliest finish time for each activity"""
        earliest_start_time = {}
        earliest_finish_time = {}
        for activity in self.tasks_list:
            if activity == self.source_task:
                earliest_start_time[activity] = 0
            else:
                earliest_start_time[activity] = max(
                    earliest_finish_time[predecessor]
                    for predecessor in self.graph.predecessors_dict[activity]
                )
            earliest_finish_time[activity] = (
                earliest_start_time[activity]
                + self.mode_details[activity][1]["duration"]
            )

        # Compute the latest start time and latest finish time for each activity
        latest_start_time = {}
        latest_finish_time = {}
        for activity in reversed(self.tasks_list):
            if activity == self.sink_task:
                latest_finish_time[activity] = earliest_finish_time[activity]
            else:
                latest_finish_time[activity] = min(
                    latest_start_time[successor]
                    for successor in self.successors[activity]
                )
            latest_start_time[activity] = (
                latest_finish_time[activity]
                - self.mode_details[activity][1]["duration"]
            )

        # Compute the slack for each activity
        slack = {}
        for activity in self.tasks_list:
            slack[activity] = (
                latest_start_time[activity] - earliest_start_time[activity]
            )

        # Create a namedtuple to store the critical path information
        CriticalPathInfo = namedtuple(
            "CriticalPathInfo", ["ES", "EF", "LS", "LF", "SLK"]
        )

        # Create a dictionary to store the critical path information for each activity
        critical_path = {}
        for activity in self.tasks_list:
            critical_path[activity] = CriticalPathInfo(
                ES=earliest_start_time[activity],
                EF=earliest_finish_time[activity],
                LS=latest_start_time[activity],
                LF=latest_finish_time[activity],
                SLK=slack[activity],
            )

        return critical_path

    def compute_critical_activities(self):
        if self.cpm is None:
            self.cpm, self.cpm_esd = self.compute_cpm()
        return [
            act
            for act in self.tasks_list
            if self.cpm[act]._LSD - self.cpm[act]._ESD == 0
        ]

    def compute_static_attributes(self):
        from dynamicRCPSP.simulator.base_simulator import FeatureEnum

        self.cpm, self.cpm_esd = self.compute_cpm()
        self.graph.full_predecessors = self.graph.ancestors_map()
        self.graph.full_successors = self.graph.descendants_map()
        cppm = self.compute_critical_path()
        for act_id in self.tasks_list:
            assert self.cpm[act_id]._ESD == cppm[act_id].ES
            assert self.cpm[act_id]._EFD == cppm[act_id].EF
            assert self.cpm[act_id]._LSD == cppm[act_id].LS
            assert self.cpm[act_id]._LFD == cppm[act_id].LF
        self.static_attributes = {
            "cpm": self.cpm,
            "cpm_esd": self.cpm_esd,
        }

        self.static_attributes[FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT] = {
            act: {
                m: min([self.mode_details[act][m]["duration"]])
                + sum(
                    [
                        min(
                            [
                                self.mode_details[succ][m]["duration"]
                                for m in self.mode_details[succ]
                            ]
                        )
                        for succ in self.successors[act]
                    ]
                )
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }
        self.static_attributes[FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT_ALL] = {
            act: {
                m: min([self.mode_details[act][m]["duration"]])
                + sum(
                    [
                        min(
                            [
                                self.mode_details[succ][m]["duration"]
                                for m in self.mode_details[succ]
                            ]
                        )
                        for succ in self.graph.full_successors[act]
                    ]
                )
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }

        self.static_attributes[FeatureEnum.GREATEST_RESOURCE_DEMAND] = {
            act: {
                m: self.mode_details[act][m]["duration"]
                * sum(self.mode_resources_matrix[act][m])
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }
        self.static_attributes[FeatureEnum.TOTAL_PREDECESSOR_COUNT] = np.array(
            [0] + [len(self.graph.full_predecessors[act]) for act in self.tasks_list]
        )
        self.static_attributes[FeatureEnum.IMMEDIATE_PREDECESSOR_COUNT] = np.array(
            [0]
            + [
                len(self.graph.predecessors_dict.get(act, set()))
                for act in self.tasks_list
            ]
        )
        self.static_attributes[FeatureEnum.TOTAL_SUCCESSOR_COUNT] = np.array(
            [0] + [len(self.graph.full_successors[act]) for act in self.tasks_list]
        )
        self.static_attributes[FeatureEnum.IMMEDIATE_SUCCESSOR_COUNT] = np.array(
            [0] + [len(self.successors[act]) for act in self.tasks_list]
        )

        self.static_attributes[FeatureEnum.AVG_TASK_DURATION] = np.array(
            [0] + [np.mean(self.mode_duration_matrix[act]) for act in self.tasks_list]
        )
        self.static_attributes[FeatureEnum.MAX_TASK_DURATION] = np.array(
            [0] + [np.max(self.mode_duration_matrix[act]) for act in self.tasks_list]
        )
        self.static_attributes[FeatureEnum.MIN_TASK_DURATION] = np.array(
            [0] + [np.min(self.mode_duration_matrix[act]) for act in self.tasks_list]
        )

        self.static_attributes[FeatureEnum.AVG_RESOURCE_REQUIREMENT] = {
            act: {
                m: np.sum(self.mode_resources_matrix[act][m]) / len(self.resources_list)
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }
        self.static_attributes[FeatureEnum.MAX_RESOURCE_REQUIREMENT] = {
            act: {
                m: np.max(self.mode_resources_matrix[act][m])
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }
        self.static_attributes[FeatureEnum.MIN_RESOURCE_REQUIREMENT] = {
            act: {
                m: np.min(self.mode_resources_matrix[act][m])
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }

        self.static_attributes[FeatureEnum.AVG_RESOURCE_CAPACITY] = sum(
            self.resources.values()
        ) / len(self.resources_list)
        self.static_attributes[FeatureEnum.MAX_RESOURCE_CAPACITY] = max(
            self.resources.values()
        )
        self.static_attributes[FeatureEnum.MIN_RESOURCE_CAPACITY] = min(
            self.resources.values()
        )
        self.static_attributes[FeatureEnum.RESOURCE_REQUIRED] = {
            act: {
                m: sum(
                    [
                        (1 if self.mode_details[act][m][res] else 0)
                        for res in self.resources
                    ]
                )
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }
        self.static_attributes[FeatureEnum.RESOURCE_REQUIRED_VECTOR] = {
            act: {
                m: np.array(
                    [
                        (1 if self.mode_details[act][m][res] else 0)
                        for res in self.resources
                    ]
                )
                for m in self.mode_details[act]
            }
            for act in self.tasks_list
        }
    @property
    def number_of_resources(self) -> int:
        return len(self.resources_list)
