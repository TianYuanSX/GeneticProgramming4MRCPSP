import abc
from enum import Enum
from functools import partial
import numba.typed
import os
import scipy.stats
import numpy as np
from typing import Dict, List, Set, Tuple, Iterable, Union, Hashable

from dynamicRCPSP.gp.representation.multitreegp import MultiPrimitiveTree
from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
from dynamicRCPSP.problem.rcpsp_solution import RCPSPSolution
from dynamicRCPSP.simulator.base_simulator import (
    EligbleOptionEnum,
    Simulator,
)
import numba

# typing
ACTIVITY = int
DURATION = int
MODE = int
START_TIME = int
FINISH_TIME = int
PRIORITY = float


class ActivityOrderingMethod(Enum):
    KEEP_ALL = "all"
    TRUNC = "trunc"
    KNEE = "knee"


class GroupSelectionMethod(Enum):
    EXHAUSTIVE_ENUMERATION = "exhaustive_enumeration"
    TREE_ENUMERATION = "tree_enumeration"


class DecisionSituationType(Enum):
    ORDERING = "activity_ordering"
    GROUP_SELECTION = "group_selection"

class DecisionSituationApplyingMode(Enum):
    INDEPENDENT = "INDEPENDENT"# each situation (from ordering and group selection) is applied independently
    # the situation from ordering is applied first, 
    # then the situation from group selection is applied on the filtered eligibles.
    # Actually, only ordering situation is used in this mode.
    DEPENDENT = "DEPENDENT" 

class PCVectorFormatEnum(Enum):
    ALL_COMBINED = "COMBINED"
    SEPERATE_BY_TYPE_COMBINED_BY_SITUATION = "SEPERATE_BY_TYPE_COMBINED_BY_SITUATION" # currently only used in MAP-Elites
    SEPERATE_BY_SITUATION = "SEPERATE_BY_SITUATION"


class GroupSelectionDynamicSimulator(Simulator):
    def __init__(
        self,
        eligible_option: EligbleOptionEnum = EligbleOptionEnum.Ndelay,
        activity_ordering_method: str = "knee",
        group_selection_method: str = "tree_enumeration",
        group_remove_subsets: bool = False,
    ):
        super().__init__(eligible_option)
        if isinstance(activity_ordering_method, str):
            activity_ordering_method = ActivityOrderingMethod(activity_ordering_method)
        if isinstance(group_selection_method, str):
            group_selection_method = GroupSelectionMethod(group_selection_method)

        self.activity_subset_selection_handler = None
        self.activity_group_selection_handler = None

        match activity_ordering_method:
            case ActivityOrderingMethod.KEEP_ALL:
                self.activity_subset_selection_handler = (
                    self.activity_subset_selection_keep_all
                )
            case ActivityOrderingMethod.TRUNC:
                self.activity_subset_selection_handler = (
                    self.activity_subset_selection_truncate
                )
            case ActivityOrderingMethod.KNEE:
                self.activity_subset_selection_handler = (
                    self.activity_subset_selection_knee_point
                )

            case _:
                raise ValueError(
                    f"Invalid activity ordering method: {activity_ordering_method}"
                )
        match group_selection_method:
            case GroupSelectionMethod.EXHAUSTIVE_ENUMERATION:
                self.activity_group_selection_handler = partial(
                    self.activity_group_selection_tree_enumeration,
                    remove_subsets=group_remove_subsets,
                )
            case GroupSelectionMethod.TREE_ENUMERATION:
                self.activity_group_selection_handler = partial(
                    self.activity_group_selection_tree_enumeration,
                    remove_subsets=group_remove_subsets,
                )
            case _:
                raise ValueError(
                    f"Invalid combination selection: {group_selection_method}"
                )
        self.decision_situations: (
            "GroupSelectionDynamicSimulator.DecisionSituationStore"
        ) = GroupSelectionDynamicSimulator.DecisionSituationStore(
            DecisionSituationType.ORDERING,
            DecisionSituationType.GROUP_SELECTION,
        )

    class DecisionSituationStore(dict):
        def __init__(self, *situation_types: DecisionSituationType):
            """Store for decision situations of different types."""
            super().__init__()
            for situation_type in situation_types:
                self[situation_type] = []

        def clear(self):
            for key in self.keys():
                self[key] = []

        def save_to_file(self, file_path: str):
            """Save these situations in a pickle file

            Args:
                file_path (str): File path to save the situations
            """
            import pickle

            pickle.dump(self, open(file_path, "wb"))

        def load_from_file(self, file_path: str):
            """Load these situations from a pickle file

            Args:
                file_path (str): File path to load the situations
            """
            import pickle
            with open(file_path, "rb") as f:
                loaded: "GroupSelectionDynamicSimulator.DecisionSituationStore" = pickle.load(f)
            for key in loaded.keys():
                self[key] = loaded[key]

        def filter(self):
            pass

    def updateStatus(self, activeSet, completed, finish_times):
        """Advance to the next decision time point.
           根据activeSet找到finish times中相应的数字，并取出其最小值
           更新active set, complete set，以及当前的时间

        Args:
            time (int): _description_
        """

        min_finish_time = min([finish_times[activity_id] for activity_id in activeSet])

        min_activity_ids = [
            activity_id
            for activity_id in activeSet
            if finish_times[activity_id] == min_finish_time
        ]

        for activity_id in min_activity_ids:
            activeSet.remove(activity_id)
            completed.add(activity_id)
        self.current_time = min_finish_time

    def updateEligible(
        self, current_time
    ) -> List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]]:
        """Update the eligible set based on the current time and the completion of the activities.
        ndelay_factor: the factor to determine the threshold of the minimum start time, range from 0 to 1
        """
        eligible = list()
        unscheduled = (
            self.rcpsp_problem.tasks_set
            - self.active
            - self.completed
            - set([x[0] for x in self.queued])
        )

        max_start_time = 0
        max_non_delay_finish_time = 0
        self.minimum_start_time.clear()
        for activity in unscheduled:
            if self.rcpsp_problem.graph.predecessors_dict[activity] <= self.completed:
                for mode in self.rcpsp_problem.mode_details[activity].keys():
                    start = self.earliestStart(current_time, activity, mode)
                    # update the minimum and maximum start time
                    if start > max_start_time:
                        max_start_time = start
                    if start == current_time:
                        max_non_delay_finish_time = max(
                            max_non_delay_finish_time,
                            start
                            + self.rcpsp_problem.mode_details[activity][mode][
                                "duration"
                            ],
                        )
                    # add to the eligible set
                    eligible.append(
                        (
                            activity,
                            mode,
                            start,
                            start
                            + self.rcpsp_problem.mode_details[activity][mode][
                                "duration"
                            ],
                        )
                    )
                    # update the minimum start time
                    self.minimum_start_time[(activity, mode)] = start
        # compute dynamic CPM
        self._compute_dynamic_cpm(eligible)
        # if len(eligible) == 0:
        #     return []
        if self.eligible_option == EligbleOptionEnum.All:
            result = eligible
        elif self.eligible_option == EligbleOptionEnum.Expanded:
            result = [x for x in eligible if x[3] <= max_non_delay_finish_time]
        elif self.eligible_option == EligbleOptionEnum.Ndelay:
            result = [x for x in eligible if x[2] <= current_time]
        return result

    def scheduleActivity(
        self,
        activity: ACTIVITY,
        mode: MODE,
        start_time,
        sampled_duration: dict[ACTIVITY, Dict[MODE, DURATION]],
    ):
        """安排activity在mode下的开始时间，同时更新资源的可用性"""
        duration = sampled_duration[activity][mode]
        self.actual_duration[activity] = duration
        self.finish_times[activity] = start_time + duration
        self.active.add(activity)
        self.mode_dict[activity] = mode
        # update resource availability
        resource_req = self.rcpsp_problem.mode_resources_matrix[activity][mode].reshape(
            -1, 1
        )
        self.resource_avail_in_time[
            :, start_time : start_time + duration
        ] -= resource_req

    def earliestStart(self, from_time: int, activity: ACTIVITY, mode: MODE):
        """计算activity在mode从from_time开始的最早开始时间。需要检查资源是否足够。

        Args:
            from_time (int): 从什么时间开始
            activity (ACTIVITY): activity id
            mode (MODE): mode id
        """
        duration = self.rcpsp_problem.mode_details[activity][mode]["duration"]
        resource_req = self.rcpsp_problem.mode_resources_matrix[activity][mode].reshape(
            -1, 1
        )
        result: np.array = self.resource_avail_in_time - resource_req

        for t in range(from_time, result.shape[1] - duration + 1):
            if np.all(result[:, t : t + duration] >= 0):
                return t
        return float("inf")

    def checkScheduledSet(self, current_time, scheduled: list):
        """根据当前时间，检查scheduled set中是否有activity可以开始，返回第一个可以开始的activity
        scheduled set 按照加入的顺序创建的，因此本身便是按照优先级排序的

        Args:
            current_time (int): 当前时间
            scheduled (Set[Tuple[ACTIVITY, MODE]]): 已经安排好但还没有开始的activity
            resource_avail_in_time (Dict): 资源的可用性，二维数组，第一维是资源id，第二维是时间
            mode_details (Dict): activity的mode信息，包含时间以及资源需求
        """
        for activity, mode in scheduled.items():
            start_time = self.earliestStart(self.current_time, activity, mode)
            if start_time <= current_time:
                scheduled.pop(activity)
                return (activity, mode)
        return None

    def _compute_dynamic_cpm(
        self, precedence_feasible_set: List[Tuple[ACTIVITY, MODE, START_TIME]]
    ):
        """Compute the dynamic CPM for the subproblem"""
        # 只考虑当前时间点下，还没有完成的任务，在计算CPM时，不考虑资源的限制
        from typing import Any
        import networkx as nx
        from discrete_optimization.rcpsp.solver.cpm import CPMObject

        # subproblem指的是还没有完成的任务组成的子图
        precedence_feasible_tasks = list(set([x[0] for x in precedence_feasible_set]))
        if not precedence_feasible_set:
            # if there is no precedence feasible tasks, we can return immediately
            # because no choice can be made
            self.dynamic_cpm = {}
            return
        if (
            len(precedence_feasible_tasks) == 1
            and precedence_feasible_tasks[0] == self.rcpsp_problem.sink_task
        ):
            # if there is no direct successors, this project is to be completed, we can return immediately
            self.dynamic_cpm = {
                self.rcpsp_problem.sink_task: CPMObject(
                    self.current_time,
                    self.current_time,
                    self.current_time,
                    self.current_time,
                )
            }
            return
        direct_successors = list(
            set(
                [
                    s
                    for t in precedence_feasible_tasks
                    for s in self.rcpsp_problem.graph.graph_nx.successors(t)
                ]
            )
        )
        _subproblem: list = (
            precedence_feasible_tasks + direct_successors + list(self.active)
        )
        # _subproblem = set(self.rcpsp_problem.tasks_list) - set(self.completed)
        cpm_nodes: Dict[Any, CPMObject] = {
            n: CPMObject(None, None, None, None) for n in _subproblem
        }
        _subgraph: nx.DiGraph = self.rcpsp_problem.graph.graph_nx.subgraph(_subproblem)
        subgraph_size = _subgraph.number_of_nodes()
        # earliest start and finish
        ## for those activities can scheduled immediately (predecessors already finished)
        for act in precedence_feasible_tasks:
            cpm_nodes[act]._ESD = self.current_time
            cpm_nodes[act]._EFD = (
                self.current_time + self.rcpsp_problem.mode_details[act][1]["duration"]
            )
        for act in self.active:
            cpm_nodes[act]._EFD = self.finish_times[act]
            cpm_nodes[act]._LFD = self.finish_times[act]
        # schedueld指的是已经被计算好的任务，初始情况下包含的是active和eligible
        _scheduled = precedence_feasible_tasks + list(self.active)  #

        while len(_scheduled) < subgraph_size:
            _unscheduled = list(set(_subproblem) - set(_scheduled))
            # find the first one satisfying precedence constraints
            for i in range(len(_unscheduled)):
                cur_act = _unscheduled[i]
                pred_acts = list(_subgraph.predecessors(cur_act))
                if set(pred_acts) <= set(_scheduled):
                    # if no precedence tasks, earliest start time would be current time
                    max_pred_finish_time = self.current_time
                    for j in pred_acts:
                        max_pred_finish_time = max(
                            max_pred_finish_time, cpm_nodes[j]._EFD
                        )
                    cpm_nodes[cur_act]._ESD = max_pred_finish_time
                    cpm_nodes[cur_act]._EFD = (
                        max_pred_finish_time
                        + self.rcpsp_problem.mode_details[cur_act][1]["duration"]
                    )
                    _scheduled.append(cur_act)
        # backward
        ## initialization
        # find the activities without successors(sinks)
        _scheduled = []
        for act in direct_successors:
            if not list(_subgraph.successors(act)):
                cpm_nodes[act]._LFD = cpm_nodes[act]._EFD
                cpm_nodes[act]._LSD = cpm_nodes[act]._ESD
                _scheduled.append(act)
        while len(_scheduled) < subgraph_size:
            _unscheduled = list(set(_subproblem) - set(_scheduled))
            _unscheduled.reverse()
            for i in range(len(_unscheduled)):
                cur_act = _unscheduled[i]
                succ_acts = list(_subgraph.successors(cur_act))
                if set(succ_acts) <= set(_scheduled):
                    min_succ_start_time = self.rcpsp_problem.horizon
                    for j in succ_acts:
                        min_succ_start_time = min(
                            min_succ_start_time, cpm_nodes[j]._LSD
                        )
                    cpm_nodes[cur_act]._LFD = min_succ_start_time
                    cpm_nodes[cur_act]._LSD = (
                        min_succ_start_time
                        - self.rcpsp_problem.mode_details[cur_act][1]["duration"]
                    )
                    _scheduled.append(cur_act)
        self.dynamic_cpm = cpm_nodes

    def buildSolution(
        self,
        domain: RCPSPModel,
        activity_subset_selection_func: callable,
        activity_group_selection_func: callable,
        ndelay_factor=0,
        sampled_duration: dict[ACTIVITY, Dict[MODE, DURATION]] = None,
        return_solution: bool = False,
        logdir=None,
        record_decision_situations: bool = False,
    ) -> RCPSPSolution:
        # problem information
        self.rcpsp_problem: RCPSPModel = domain
        mode_details = domain.mode_details
        num_resources = len(domain.renewable_resources_list)
        num_tasks = len(domain.tasks_list)
        if sampled_duration is None:
            sampled_duration = {
                act: {
                    mode: mode_details[act][mode]["duration"]
                    for mode in mode_details[act]
                }
                for act in mode_details
            }
        # definition & initialization of SGS
        self.current_time = 0
        self.decision_set: List[Tuple[ACTIVITY, MODE, START_TIME]] = None
        self.mode_dict: Dict[ACTIVITY, MODE] = {1: 1}  # sink task is added first
        self.active: Set[ACTIVITY] = {1}  # processing task, sink task is added first
        self.queued: Dict[ACTIVITY, MODE] = {}  # scheduled but not start
        self.completed: Set[ACTIVITY] = set()  # already completed
        # resource availability in time
        new_horizon = int(
            self.rcpsp_problem.horizon * self.rcpsp_problem.horizon_multiplier
        )
        self.resource_avail_in_time = np.tile(
            np.array(list(domain.resources.values()))[:, np.newaxis], (1, new_horizon)
        )
        self.minimum_start_time = {}
        # actual duration
        self.actual_duration = np.zeros(num_tasks + 1, dtype=int)
        # finish time
        self.finish_times = np.zeros(
            num_tasks + 1, dtype=int
        )  # the finish time of each task

        # intialize the cached values
        self.cached_data: dict = {}

        if __debug__:
            import datetime

            from dynamicRCPSP.utils.logger import LoggerManager

            self.logger = {
                "procedure_logger": LoggerManager("procedure_logger", console=False),
                "size_recorder": LoggerManager("size_recorder", console=False),
            }
            if logdir is None:
                logdir = "./logs"
            os.makedirs(logdir, exist_ok=True)
            self.logger["size_recorder"].switch_to_file(logdir, "group_size.csv")
            self.logger["size_recorder"].debug(
                "Time, Eligible size, After knee selection size, actual after-filtered size, Created Groups, Filtered Groups, Selected Group Size"
            )

            self.logger["procedure_logger"].switch_to_file(
                logdir, "dynamic_simulator.log"
            )
            self.logger["procedure_logger"].info(
                "--------------------------------------"
            )
            self.logger["procedure_logger"].info(
                "Record time: %s", datetime.datetime.now()
            )
            self.logger["procedure_logger"].info("Instance: %s", domain.file_path)
            schedule_permutation = []
            # 记录activity group的搜索过程，目前只用在choose_from_knee_branch_and_bound_all 函数中
            self.graph_log: List[json] = []  # for debugging, record the decision graph

        # 记录决策回合数
        self.decision_round = 0
        while len(self.completed) < num_tasks:
            # Go to the next decision time point. Update the active set and completed set
            self.updateStatus(self.active, self.completed, self.finish_times)
            if __debug__:
                self.logger["procedure_logger"].info(
                    ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>"
                )
                self.logger["procedure_logger"].info(
                    f"Current time={int(self.current_time)}, Active ({len(self.active)}):{self.active}, Queue ({len(self.active)}):{self.queued}, Completed ({len(self.active)}):{self.completed}, Current res:{self.resource_avail_in_time[:, self.current_time]}"
                )
            while next := self.checkScheduledSet(self.current_time, self.queued):
                self.scheduleActivity(
                    next[0], next[1], self.current_time, sampled_duration
                )
                if __debug__:
                    self.logger["procedure_logger"].info(
                        f"Checking scheduled set:{self.queued}"
                    )
                    self.logger["procedure_logger"].info(
                        f"Activity {next[0]} in mode {next[1]} (Queue set) is scheduled at {self.current_time}"
                    )
                    self.logger["procedure_logger"].info(
                        "Now active set: %s", self.active
                    )
                    schedule_permutation.append((next[0], next[1]))
            if not len(self.queued):
                # update the eligible set
                # according to the current time and current resource availability
                while eligibiles := self.updateEligible(self.current_time):
                    self.decision_round += 1
                    self.decision_set = eligibiles
                    # Activity ordering decision
                    if record_decision_situations:
                        self.decision_situations[DecisionSituationType.ORDERING].append(
                            DecisionSituation(
                                decision_type=DecisionSituationType.ORDERING,
                                current_time=self.current_time,
                                eligibiles=list((x[0], x[1]) for x in eligibiles),
                                instance=domain,
                                active=self.active,
                                queued=self.queued,
                                completed=self.completed,
                                resource_avail_in_time=self.resource_avail_in_time,
                                dynamic_cpm=self.dynamic_cpm,
                            )
                        )
                    activity_subset, _ = activity_subset_selection_func(eligibiles)
                    # Activity group selection decision
                    selected_combo, decision_log = activity_group_selection_func(
                        activity_subset
                    )
                    if record_decision_situations:
                        self.decision_situations[
                            DecisionSituationType.GROUP_SELECTION
                        ].append(
                            DecisionSituation(
                                decision_type=DecisionSituationType.GROUP_SELECTION,
                                current_time=self.current_time,
                                eligibiles=activity_subset,
                                instance=domain,
                                active=self.active,
                                queued=self.queued,
                                completed=self.completed,
                                resource_avail_in_time=self.resource_avail_in_time,
                                dynamic_cpm=self.dynamic_cpm,
                                activity_groups=list(
                                    decision_log.get("priority_values", dict()).keys()
                                ),
                            )
                        )

                    for act_id, mode_id in selected_combo:
                        assert (
                            self.earliestStart(self.current_time, act_id, mode_id)
                            == self.current_time
                        ), f"The selected activity {act_id} is not started at current time {self.current_time}!"
                        self.scheduleActivity(
                            act_id, mode_id, self.current_time, sampled_duration
                        )

        if __debug__:
            self.logger["procedure_logger"].info(
                f"Finish time: {int(max(self.finish_times))}"
            )
            self.logger["procedure_logger"].info(
                f"Schedule permutation: {schedule_permutation}"
            )
            # use json to log the decision graph
            import json

            with open(os.path.join(logdir, f"search_tree.json"), "w") as f:
                json.dump(self.graph_log, f, indent=4, ensure_ascii=False)

        if return_solution:
            # in debug mode, we check the feasibility of the solution
            # 1. convert the solution to RCPSPSolution
            rcpsp_schedule: Dict[ACTIVITY, Dict[str, int]] = {}
            for act_id, finish_time in enumerate(self.finish_times[1:], start=1):
                rcpsp_schedule[act_id] = {
                    "start_time": finish_time - self.actual_duration[act_id],
                    "end_time": finish_time,
                }
            # 2. check the feasibility of the solution
            rcpsp_sol = RCPSPSolution(
                self.rcpsp_problem,
                rcpsp_permutation=None,
                rcpsp_schedule=rcpsp_schedule,
                rcpsp_modes=self.mode_dict,
                rcpsp_actual_duration=self.actual_duration,
                rcpsp_schedule_feasible=True,
                standardised_permutation=None,
                resource_avail_in_time=np.copy(
                    self.resource_avail_in_time[:, : self.current_time]
                ),
            )
            assert self.rcpsp_problem.satisfy(
                rcpsp_sol
            ), "The solution is not feasible!"
            return int(max(self.finish_times)), rcpsp_sol
        else:
            return int(max(self.finish_times))  # return makespan

    def choose_knee_point_dfs_max(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]],
        priority_func: callable,
        mode_func: callable,
        priority_extre: str = "min",
        mode_extre: str = "min",
        remove_subsets: bool = False,
        order_func: callable = None,
    ):
        """
        1. 使用ordering func对所有的activity-mode tuple计算priority values，排序
        2. 使用knee point截断，截断前后只每个activity只保留一个mode
        3. 在knee point selection前还是后移除其他mode由remove_subsets决定
        4. 创建若干combination，使用priority_func计算combinations的优先级
        """

        import math
        from itertools import combinations

        if len(eligibles) == 1:
            # 如果只有一个eligible，则直接返回
            return [(eligibles[0][0], eligibles[0][1])]

        # 计算每个activity-mode的优先级
        individual_priority_values = {}
        for activity, mode, _, _ in eligibles:
            self.cur_act = activity
            self.cur_mode = mode
            individual_priority_values[(activity, mode)] = order_func()

        # 每个activity只保留一个mode
        sorted_individual_priority_values = sorted(
            individual_priority_values.items(), key=lambda x: x[1]
        )
        cleaned_individual_priority_values = []
        activity_set = set()
        for (activity, mode), priority in sorted_individual_priority_values:
            if activity not in activity_set:
                activity_set.add(activity)
                cleaned_individual_priority_values.append(((activity, mode), priority))

        # knee point selection
        min_individual_priority = cleaned_individual_priority_values[0][1]
        max_individual_priority = cleaned_individual_priority_values[-1][1]
        line_k = (max_individual_priority - min_individual_priority) / len(
            cleaned_individual_priority_values
        )
        line_b = min_individual_priority
        knee_point = 0
        min_distance = 0
        for i, (key, value) in enumerate(cleaned_individual_priority_values):
            # 点到直线距离公式
            distance = abs(line_k * i + line_b - value) / math.sqrt(line_k**2 + 1)
            if distance > min_distance:
                min_distance = distance
                knee_point = i
        if knee_point > 10:
            knee_point = 10
        knee_selection_list = cleaned_individual_priority_values[: knee_point + 1]
        knee_selection_dict = {key: value for key, value in knee_selection_list}

        # 创建若干combination，使用priority_func计算combinations的优先级
        all_combinations = []

        # 遍历活动数量，从 1 个活动到所有活动
        for r in range(1, len(knee_selection_dict) + 1):
            # 选取 r 个活动组合
            combo = combinations(knee_selection_dict.keys(), r)
            all_combinations.extend(combo)

        ###########################################
        # Don't change the code below

        # 过滤掉不满足同时开始的组合
        candidate_combinations = []
        current_resource_avail = self.resource_avail_in_time[:, self.current_time]
        count = 0
        for combo in all_combinations:
            # 检查是否满足同时开始的条件 (non-delay schedule的情形下)
            resource_consumed = np.sum(
                [
                    self.rcpsp_problem.mode_resources_matrix[com[0]][com[1]]
                    for com in combo
                ],
                axis=0,
            )
            count += 1
            if np.all(current_resource_avail - resource_consumed >= 0):
                candidate_combinations.append(combo)
        print(count)

        if remove_subsets:
            # 过滤掉子集
            max_combinations = []
            for combo in candidate_combinations:
                if not any(
                    set(combo).issubset(set(other))
                    for other in candidate_combinations
                    if combo != other
                ):
                    max_combinations.append(combo)
            candidate_combinations = max_combinations

    def activity_subset_selection_keep_all(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]],
        order_func: callable,
        return_details=False,
    ):
        """不对eligible 进行筛选，直接返回所有的eligible activity-mode pair
        如果使用此函数+exhausted enumeration，则可用于复现IEEE CEC 2025的算法

        Args:
            eligibles (List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]]): 待决策的activity-mode pair列表
            order_func (callable): 负责activity ordering的函数
            return_details (bool, optional): 是否返回决策详情. Defaults to False.
        """
        if return_details:
            raise NotImplementedError(
                "return_details is not implemented for keep_all method."
            )
        return [(activity, mode) for activity, mode, _, _ in eligibles]

    def activity_subset_selection_truncate(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]],
        order_func: callable,
        truncate_value: int,
        return_details=False,
    ):
        """使用order_func对eligibles中的activity-mode pair进行排序。
        随后直接根据预设的truncate值截断，然后返回输出。
        TODO: 待填坑

        Args:
            eligibles (List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]]): 待决策的activity-mode pair列表
            order_func (callable): 负责activity ordering的函数
            truncate_value (int): 用于截断的位数
            return_details (bool, optional): 是否返回决策详情. Defaults to False.
        """
        if return_details:
            raise NotImplementedError(
                "return_details is not implemented for truncate method."
            )

        return [(pair[0], pair[1]) for pair in eligibles[:truncate_value]]

    def activity_subset_selection_knee_point(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]],
        order_func: callable,
        return_details=False,
    ):
        """
        使用knee point和order_func从eligibles中选出一组活动, 步骤如下：
        1. 使用order_func对eligible中的activity-mode tuple计算priority value，
        2. 将这些tuples按照priority values升序排列，每个activity只保留一个mode
        3. 使用knee point选出promising tuples


        Args:
            eligibles (List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]]): Eligible activity mode tuples
            order_func (callable, optional): Activity priority calculation function.
            return_details (bool, optional): 是否返回决策详情. Defaults to False.

        Returns:
            _type_: _description_
        """
        import math

        if return_details:
            decision_log = {
                "method": "knee_point_activity_subset_selection",
                "eligibles": eligibles,
                "choice": None,
                "priority_values": None,
            }

        if len(eligibles) == 1:
            # 如果只有一个eligible，则直接返回
            if return_details:
                decision_log["choice"] = [(eligibles[0][0], eligibles[0][1])]
                decision_log["priority_values"] = {
                    (eligibles[0][0], eligibles[0][1]): -999
                }
                return [(eligibles[0][0], eligibles[0][1])], decision_log
            return [(eligibles[0][0], eligibles[0][1])], None

        # 计算每个activity-mode的优先级
        individual_priority_values = {}
        for pair in eligibles:
            self.cur_act = pair[0]
            self.cur_mode = pair[1]
            individual_priority_values[(self.cur_act, self.cur_mode)] = order_func()

        # 每个activity只保留一个mode
        sorted_individual_priority_values = sorted(
            individual_priority_values.items(), key=lambda x: x[1]
        )
        unique_activity_mode_priorities = []
        activity_set = set()
        for (activity, mode), priority in sorted_individual_priority_values:
            if activity not in activity_set:
                activity_set.add(activity)
                unique_activity_mode_priorities.append(((activity, mode), priority))

        # knee point selection
        min_individual_priority = unique_activity_mode_priorities[0][1]
        max_individual_priority = unique_activity_mode_priorities[-1][1]
        line_k = (max_individual_priority - min_individual_priority) / len(
            unique_activity_mode_priorities
        )
        line_b = min_individual_priority
        knee_point = 0
        min_distance = 0
        for i, (key, value) in enumerate(unique_activity_mode_priorities):
            # 点到直线距离公式
            distance = abs(line_k * i + line_b - value) / math.sqrt(line_k**2 + 1)
            if distance > min_distance:
                min_distance = distance
                knee_point = i
        # DEUBG variable
        if __debug__:
            promosing_activities = knee_point + 1
        if knee_point > 10:
            knee_point = 10
        (knee_selection_result) = [
            activity_mode_pair
            for activity_mode_pair, priority_value in unique_activity_mode_priorities[
                : knee_point + 1
            ]
        ]
        if return_details:
            decision_log["choice"] = list(knee_selection_result)
            decision_log["priority_values"] = individual_priority_values
            return knee_selection_result, decision_log
        return knee_selection_result, None

    def activity_group_selection_exhaustive_enumeration(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]],
        priority_func: callable,
        priority_extre: str = "min",
        remove_subsets: bool = False,
        return_details=False,
    ):
        """采用Python内置函数，对eligible activity-mode pairs 生成若干种组合，然后再根据当前的资源状况移除不可行的组合
        remove_subsets可用于指示是否进一步移除subsets。如果该值为True，则意味着只保留包含最大可行的activity group
        该方法搭配

        Args:
            eligibles (List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]]): 待决策的activity-mode pair列表
            priority_func (callable): 负责activity优先级评估的函数
            priority_extre (str, optional): 优先级选择的极值类型. Defaults to "min".
            remove_subsets (bool, optional): 是否移除子集. Defaults to False.
            return_details (bool, optional): 是否返回决策详情. Defaults to False.
        """
        from itertools import combinations, product

        if len(eligibles) == 1:
            # 如果只有一个eligible，则直接返回
            return [(eligibles[0][0], eligibles[0][1])]

        # 按活动 ID 分组
        grouped = {}
        for activity, mode, _, _ in eligibles:
            if activity not in grouped:
                grouped[activity] = []
            grouped[activity].append((activity, mode))

        # 将分组转为列表
        grouped_values = list(grouped.values())

        # 将分组转为列表
        grouped_values = list(grouped.values())
        if len(grouped_values) > 8:
            grouped_values = grouped_values[:8]  # 限制组合数量，避免过多组合
        # 存储所有结果
        all_combinations = []

        # 遍历活动数量，从 1 个活动到所有活动
        for r in range(1, len(grouped_values) + 1):
            # 选取 r 个活动组合
            for activities_subset in combinations(grouped_values, r):
                # 为当前选取的活动组合生成模式的笛卡尔积
                for combo in product(*activities_subset):
                    all_combinations.append(combo)

        # 过滤掉不满足同时开始的组合
        candidate_combinations = []
        current_resource_avail = self.resource_avail_in_time[:, self.current_time]
        for combo in all_combinations:
            # 检查是否满足同时开始的条件 (non-delay schedule的情形下)
            resource_consumed = np.sum(
                [
                    self.rcpsp_problem.mode_resources_matrix[com[0]][com[1]]
                    for com in combo
                ],
                axis=0,
            )
            if np.all(current_resource_avail - resource_consumed >= 0):
                candidate_combinations.append(combo)

        if remove_subsets:
            # 过滤掉子集
            max_combinations = []
            for combo in candidate_combinations:
                if not any(
                    set(combo).issubset(set(other))
                    for other in candidate_combinations
                    if combo != other
                ):
                    max_combinations.append(combo)
            candidate_combinations = max_combinations

        # 计算这些组合的优先级
        priority_values: Dict[Hashable, Tuple[int]] = {}
        for combo in candidate_combinations:
            self.cur_combination = combo
            self.cached_data.clear()
            priority_values[combo] = priority_func()
        # 选取优先级最高的组合
        if priority_extre == "min":
            selected_combo = min(priority_values, key=priority_values.get)
        elif priority_extre == "max":
            selected_combo = max(priority_values, key=priority_values.get)
        else:
            raise ValueError(
                f"priority_extre could be either 'min' or 'max', but not {priority_extre}"
            )
        if __debug__:
            self.logger["procedure_logger"].info(
                f"Eligible set ({len(eligibles)}): {eligibles}"
            )
            self.logger["procedure_logger"].info(
                f"Candidate combinations ({len(candidate_combinations)}): {candidate_combinations}"
            )
            self.logger["procedure_logger"].info(
                f"Max combinations ({len(locals().get('max_combinations',''))}): {locals().get('max_combinations','')}"
            )
            priority_values_str = {
                choice: int(
                    priority_values[choice]
                )  # convert numpy.int64 to int, np.int64(xxx) will not be shown in the log
                for choice in priority_values
            }
            self.logger["procedure_logger"].info(
                f"Priority values: {priority_values_str}"
            )
            self.logger["procedure_logger"].info(f"Chosen combo: {selected_combo}")
            self.logger["size_recorder"].debug(
                f"{self.current_time}, {len(eligibles)}, {len(all_combinations)}, {len(candidate_combinations)}, {len(selected_combo)}"
            )
        if return_details:
            decision_log = {
                "method": "exhaustive_enumeration_activity_group_selection",
                "eligibles": eligibles,
                "choice": list(selected_combo),
                "priority_values": {
                    choice: int(
                        priority_values[choice]
                    )  # convert numpy.int64 to int, np.int64(xxx) will not be shown in the log
                    for choice in priority_values
                },
            }
            return selected_combo, decision_log
        return selected_combo, None

    def activity_group_selection_tree_enumeration(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]],
        priority_func: callable,
        priority_extre: str = "min",
        remove_subsets: bool = False,
        return_details: bool = False,
    ):
        """使用tree search的方式逐步枚举可行的combination，并计算各个candidate combination的优先度。该方法相对于使用了python原生的组合生成函数activity_group_selection_exhaustive_enumeration更加快速。原因在于节点的扩展是基于当前组合是否可行的基础上，如果后续节点不可行，则会停止扩展。


        Args:
            eligibles (List[Tuple[ACTIVITY, MODE, START_TIME, FINISH_TIME]]): 带决策的activity-mode pair
            priority_func (callable): 评估函数
            priority_extre (str, optional): 评估函数的preference。该参数在本方法中无效. Defaults to "min".
            remove_subsets (bool, optional): 是否移除子集。该参数在本方法中无效. Defaults to False.
            return_details (bool, optional): 是否返回详细信息。Defaults to False.

        Returns:
            _type_: _description_
        """

        # branch and bound
        def check_feasible(cur_combination, new_item):
            # 过滤掉不满足同时开始的组合
            current_resource_avail = self.resource_avail_in_time[:, self.current_time]
            new_combination = cur_combination.copy()
            new_combination.append(new_item)
            # 检查是否满足同时开始的条件 (non-delay schedule的情形下)
            resource_consumed = np.sum(
                [
                    self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                    for comb in new_combination
                ],
                axis=0,
            )
            if np.all(current_resource_avail - resource_consumed >= 0):
                return True
            return False

        if return_details:
            decision_log = {
                "method": "activity_group_selection_tree_enumeration",
                "eligibles": eligibles,
                "choice": None,
                "priority_values": {},
            }
        if __debug__:
            import networkx as nx

            log_graph = nx.Graph(
                round=self.decision_round, time=self.current_time.item()
            )
            node_id_mapping = {}

        import heapq

        # 使用id来区分不同的组合，避免堆中出现相同的组合
        # 这样可以确保每个组合都是唯一的
        max_id = 0

        heap = [
            (0, max_id, [], list(eligibles))
        ]  # (priority, id, combination, eligibles)

        if __debug__:
            log_graph.add_node(
                max_id,
                selected=[],
                remaining=list(eligibles),
                priority=0,
                final_decision=False,
            )
        best_cost = float("inf")
        best_combination = None
        while heap:
            cost, cur_id, combination, remaining = heapq.heappop(heap)
            if not remaining:
                # 如果没有剩余的活动，检查当前组合的优先级
                if cost < best_cost:
                    best_cost = cost
                    best_combination = combination
                continue

            has_successor = False
            for i in range(len(remaining)):
                is_feasible = check_feasible(combination, remaining[i])
                if not is_feasible:
                    # 如果当前组合不可行，跳过
                    continue
                if is_feasible and not has_successor:
                    # 如果该节点存在任何一个可行的后继节点，则将has_successor设为True
                    # 如果遍历完该节点的所有后继节点后，has_successor仍然为False，则说明该节点没有可行的后继节点
                    # 该节点的组合是一个叶子节点，将该节点压入到堆中，并设置为到达goal的状态
                    has_successor = True
                new_combination = combination + [remaining[i]]
                new_remaining = remaining[i + 1 :]
                self.cur_combination = new_combination
                self.cached_data.clear()
                new_cost = priority_func()
                if return_details:
                    decision_log["priority_values"][tuple(new_combination)] = new_cost
                max_id += 1
                heapq.heappush(heap, (new_cost, max_id, new_combination, new_remaining))
                if __debug__:
                    log_graph.add_node(
                        max_id,
                        selected=new_combination,
                        remaining=new_remaining,
                        priority=new_cost.item(),
                        final_decision=False,
                    )
                    log_graph.add_edge(cur_id, max_id)
                    node_id_mapping[tuple(new_combination)] = max_id
            if not has_successor:
                heapq.heappush(heap, (cost, max_id, combination, []))

        if __debug__:
            # 记录最终的决策
            final_id = node_id_mapping.get(tuple(best_combination), None)
            if final_id is not None:
                log_graph.nodes[final_id]["final_decision"] = True
                log_graph.nodes[final_id]["priority"] = best_cost.item()
            # 添加到graph_log中
            self.graph_log.append(nx.node_link_data(log_graph))
            # 流程记录
            self.logger["procedure_logger"].info(
                f"Eligible set ({len(eligibles)}): {eligibles}"
            )
            self.logger["procedure_logger"].info(f"Chosen combo: {best_combination}")
        if return_details:
            decision_log["choice"] = list(best_combination)
            return best_combination, decision_log
        return best_combination, None

    def activity_group_selection_depth_first_search(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE]],
        priority_func: callable,
        priority_extre: str = "min",
        remove_subsets: bool = False,
        return_details=False,
    ):
        """使用深度优先遍历的方式计算出所有的candidate feasible combinations，则使用priority function进行计算
            该方法的可靠性有待验证。
        Args:
            eligibles (List[Tuple[ACTIVITY, MODE]]): 待决策的activity-mode pairs
            priority_func (callable): 评估函数
            priority_extre (str, optional): 评估函数的偏好. Defaults to "min".
            remove_subsets (bool, optional): 是否移除子集。该参数在本函数中无效. Defaults to False.
            trace (bool, optional): 是否返回决策细节. Defaults to False.
        """

        # 使用深度优先搜索算法来生成组合
        def check_subset(cur_combination, all_sets):
            # Check if the current combination is a subset of any of the sets in all_sets
            for s in all_sets:
                if set(cur_combination).issubset(set(s)):
                    return True
            return False

        # 只是更改枚举方式
        class SearchNode:
            def __init__(self, cur_combination=[], eligibles=[], can_expand=False):
                self.combination = cur_combination
                self.eligibles = eligibles

        def check_feasible(cur_combination, new_item):
            # 过滤掉不满足同时开始的组合
            current_resource_avail = self.resource_avail_in_time[:, self.current_time]
            new_combination = cur_combination.copy()
            new_combination.append(new_item)
            # 检查是否满足同时开始的条件 (non-delay schedule的情形下)
            resource_consumed = np.sum(
                [
                    self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                    for comb in new_combination
                ],
                axis=0,
            )
            if np.all(current_resource_avail - resource_consumed >= 0):
                return True
            return False

        def dfs_max(result_set, node: SearchNode, depth: int, max_depth: int = 50):
            has_successor = False
            for i in range(len(node.eligibles)):
                is_feasible = check_feasible(node.combination, node.eligibles[i])
                if not is_feasible:
                    # 如果当前组合不可行，跳过
                    continue
                if is_feasible and not has_successor:
                    has_successor = True
                new_combination = node.combination + [node.eligibles[i]]
                new_eligibles = node.eligibles[i + 1 :]
                new_node = SearchNode(
                    cur_combination=new_combination,
                    eligibles=new_eligibles,
                )
                # print(f"Depth: {depth}, Combination: {new_combination}")
                if depth + 1 == max_depth or new_eligibles == []:
                    # 如果达到了最大的深度，或者没有后续节点
                    if check_subset(new_combination, result_set):
                        # 如果当前组合是superset的子集
                        # print(f"Subset found: {new_combination}")
                        break
                    result_set.append(tuple(node.combination + [node.eligibles[i]]))
                    break
                dfs_max(result_set, new_node, depth + 1, max_depth)
            if not has_successor:
                if check_subset(node.combination, result_set):
                    # 如果当前组合是superset的子集
                    print(f"Subset found: {node.combination}")
                    return
                result_set.append(tuple(node.combination))

        result_combinations = []
        dfs_max(
            result_combinations,
            SearchNode(cur_combination=[], eligibles=list(eligibles)),
            0,
            50,
        )
        print(f"Result combinations: {result_combinations}")
        candidate_combinations = result_combinations
        ##############################################3
        # 计算这些组合的优先级
        priority_values: Dict[Hashable, Tuple[int]] = {}
        for combo in candidate_combinations:
            self.cur_combination = combo
            self.cached_data.clear()
            priority_values[combo] = priority_func()
        # 选取优先级最高的组合
        if priority_extre == "min":
            selected_combo = min(priority_values, key=priority_values.get)
        elif priority_extre == "max":
            selected_combo = max(priority_values, key=priority_values.get)
        else:
            raise ValueError(
                f"priority_extre could be either 'min' or 'max', but not {priority_extre}"
            )
        if return_details:
            raise NotImplementedError("return_details is not implemented yet.")
        return selected_combo

    def activity_group_selection_lazy(
        self,
        activity_groups: List[List[Tuple[ACTIVITY, MODE]]],
        priority_func: callable,
        priority_extre: str = "min",
        remove_subsets: bool = False,
        return_details=False,
    ):
        """该方法用于decision situation中的activity group selection。此方法不会从eligible中创建activity group，则是直接在现有的activity group中进行评估。

        Args:
            activity_groups (List[Tuple[ACTIVITY, MODE]]): 待决策的activity groups.
            priority_func (callable): Priority function
            priority_extre (str, optional): 优先级极值. Defaults to "min".
            remove_subsets (bool, optional): 是否移除子集. Defaults to False.
            return_details (bool, optional): 是否返回详细信息. Defaults to False.
        """
        # 计算这些组合的优先级
        priority_values: Dict[Hashable, Tuple[int]] = {}
        for combo in activity_groups:
            self.cur_combination = combo
            self.cached_data.clear()
            priority_values[combo] = priority_func()
        # 选取优先级最高的组合
        if priority_extre == "min":
            selected_combo = min(priority_values, key=priority_values.get)
        elif priority_extre == "max":
            selected_combo = max(priority_values, key=priority_values.get)
        else:
            raise ValueError(
                f"priority_extre could be either 'min' or 'max', but not {priority_extre}"
            )
        if return_details:
            decision_log = {
                "method": "lazy_enumeration_activity_group_selection",
                "eligibles": None,
                "choice": list(selected_combo),
                "priority_values": priority_values,
            }
            return selected_combo, decision_log

    def _make_single_decision(
        self,
        decision_situation: "DecisionSituation",
        heuristics,
        lazy_activity_group_enumeration: bool = False,
    ) -> tuple:
        """在某个决策场景中做决策，并且返回决策结果。

        Args:
            decision_situation (DecisionSituation): 单一的决策场景，可以是activity subset selection，也可以是activity group selection
            heuristics (Callable): 已经将priority function封装好的决策函数。
            lazy_enumeration (bool, optional): 是否跳过activity group selection中的activity group enumeration.如果跳过的话， Defaults to False.

        Returns:
            tuple: 决策结果。(choice, decision_log) 的tuple
        """
        # extract the decision situation info
        self.rcpsp_problem = decision_situation.instance
        self.current_time = decision_situation.current_time
        self.decision_type = decision_situation.decision_type
        self.resource_avail_in_time = decision_situation.resource_avail_in_time
        self.active = decision_situation.active
        self.queued = decision_situation.queued
        self.completed = decision_situation.completed
        self.dynamic_cpm = decision_situation.dynamic_cpm
        self.cached_data: dict = (
            {}
        )  # make sure the cached data is cleared before each decision

        if lazy_activity_group_enumeration:
            eligibles = decision_situation.activity_groups
        else:
            eligibles = decision_situation.eligibles
        decision = heuristics(eligibles)

        return decision

    def assign_PC_on_consecutive_decision_situations(
        self,
        individual: MultiPrimitiveTree,
        PCScheme: "PhenotypeScheme",
        compile_func: callable,
        vector_format: PCVectorFormatEnum = PCVectorFormatEnum.ALL_COMBINED,
    ) -> List:
        """Order rule的输出将会变为group selection rule的输入，PC最终的输出将反映两种tree的最终输出。
        这种计算PC的方式可与BinaryScheme一起使用。

        Args:
            individual (MultiPrimitiveTree): GP 个体
            PCSchemeCombination (PhenotypeSchemeCombination): _description_
            compile_func (callable): 编译GP individual的函数
        """
        activity_subset_selection_heuristics = partial(
            self.activity_subset_selection_handler,
            order_func=compile_func(individual["ordering"]),
            return_details=True,
        )
        activity_group_selection_heuristics = partial(
            self.activity_group_selection_handler,
            priority_func=compile_func(individual["selection"]),
            return_details=True,
        )

        decision_vector = []

        # Iterate over activity ordering decision situations and encode decisions
        for situation in self.decision_situations[DecisionSituationType.ORDERING]:
            selected_activity, log = self._make_single_decision(
                situation, activity_subset_selection_heuristics
            )

            result, log = activity_group_selection_heuristics(selected_activity)
            log["eligibles"] = situation.eligibles
            encoded_vector = PCScheme.encoding(situation, log)
            decision_vector.append(encoded_vector)

        if vector_format == PCVectorFormatEnum.ALL_COMBINED:
            return np.concatenate(decision_vector)
        elif vector_format == PCVectorFormatEnum.SEPERATE_BY_SITUATION:
            return decision_vector
        

    def assign_PC_on_separate_decision_situations(
        self,
        individual: MultiPrimitiveTree,
        PCSchemeCombination: "PhenotypeSchemeCombination",
        compile_func: callable,
        vector_format: PCVectorFormatEnum = PCVectorFormatEnum.ALL_COMBINED,
    ) -> List:
        """
        给定一个multi tree GP individual，计算其在所有decision_situations下的decisions,并根据PCScheme进行编码
        """
        # compile the GP individual
        activity_subset_selection_heuristics = partial(
            self.activity_subset_selection_handler,
            order_func=compile_func(individual["ordering"]),
            return_details=True,
        )
        # 此处的activity group selection heuristic使用lazy evaluation
        activity_group_selection_heuristics = partial(
            self.activity_group_selection_lazy,
            priority_func=compile_func(individual["selection"]),
            return_details=True,
        )

        ordering_decision_vector = []
        group_decision_vector = []

        # Iterate over activity ordering decision situations and encode decisions
        for situation in self.decision_situations[DecisionSituationType.ORDERING]:
            result, log = self._make_single_decision(
                situation, activity_subset_selection_heuristics
            )
            encoded_vector = PCSchemeCombination[
                DecisionSituationType.ORDERING
            ].encoding(situation, log)
            ordering_decision_vector.append(encoded_vector)

        # Iterate over activity group decision situations and encode decisions
        for situation in self.decision_situations[
            DecisionSituationType.GROUP_SELECTION
        ]:
            result, log = self._make_single_decision(
                situation,
                activity_group_selection_heuristics,
                lazy_activity_group_enumeration=True,
            )
            encoded_vector = PCSchemeCombination[
                DecisionSituationType.GROUP_SELECTION
            ].encoding(situation, log)
            group_decision_vector.append(encoded_vector)
        # Concatenate all encoded vectors into a single decision vector
        if vector_format == PCVectorFormatEnum.ALL_COMBINED:
            return np.concatenate(ordering_decision_vector + group_decision_vector)
        elif vector_format == PCVectorFormatEnum.SEPERATE_BY_TYPE_COMBINED_BY_SITUATION:
            return np.concatenate(ordering_decision_vector), np.concatenate(group_decision_vector)
        elif vector_format == PCVectorFormatEnum.SEPERATE_BY_SITUATION:
            return ordering_decision_vector + group_decision_vector

    def apply_reference_rule_on_decision_situations(
        self, reference_rule, decision_situation_type="group_selection"
    ):

        if type(decision_situation_type) == str:
            decision_situation_type = DecisionSituationType(decision_situation_type)

        # 给定一个reference rule，计算其在所有decision_situations下的decisions
        for situation in self.decision_situations[decision_situation_type.value]:
            result, log = self._make_single_decision(situation, reference_rule)
            situation.reference_rule_decision = result
            situation.reference_rule_log = log


class PhenotypeScheme(abc.ABC):
    """用于生成Phenotype Characteristics Vector的抽象基类"""

    def __init__(
        self, simulator: GroupSelectionDynamicSimulator, compile_func: callable
    ):
        """基类需要包含一个simulator成员

        Args:
            simulator (GroupSelectionDynamicSimulator): _description_
        """
        self.simulator = simulator
        self.PC_assignment_method: callable = None
        self.compile_func = compile_func

    @abc.abstractmethod
    def encoding(self):
        pass

    @abc.abstractmethod
    def _calculate_decision_vector_length(
        self, decision_situations: List["DecisionSituation"]
    ) -> int:
        pass

    def assign_PC_vector_for_individuals(
        self, individuals: Union[MultiPrimitiveTree, List[MultiPrimitiveTree]]
    ):
        if not isinstance(individuals, list):
            individuals = [individuals]

        for individual in individuals:
            individual.decision_vector = self.PC_assignment_method(
                individual, self, self.compile_func
            )

        return True

    def generate_PC_vector(self, individual: MultiPrimitiveTree) -> List:
        """生成个体的Phenotype Characteristics Vector

        Args:
            individual (MultiPrimitiveTree): GP个体

        Returns:
            NDArray: Phenotype Characteristics Vector
        """
        return self.PC_assignment_method(individual, self, self.compile_func)


from numpy.typing import NDArray

class BinaryScheme(PhenotypeScheme):
    def __init__(self, decision_situations: List["DecisionSituation"]):
        if not decision_situations:
            raise ValueError("decision_situations cannot be empty.")
        self.decision_situations = decision_situations
        self.decision_vector_length: int = self._calculate_decision_vector_length(
            decision_situations
        )
        self.PC_assignment_method = None

    def encoding(self, decision_situation, log) -> NDArray[np.int8]:
        eligibles = decision_situation.eligibles
        chosen_pairs = log["choice"]
        encoding_vector: NDArray[np.int8] = np.zeros(len(eligibles), dtype=np.int8)
        # find the indices of chosen pairs in eligibles
        for activity, mode in chosen_pairs:
            index = eligibles.index((activity, mode))
            encoding_vector[index] = 1

        return encoding_vector

    def _calculate_decision_vector_length(self, decision_situations):
        if decision_situations[0].decision_type == DecisionSituationType.ORDERING:
            length = sum(len(situation.eligibles) for situation in decision_situations)
        elif (
            decision_situations[0].decision_type
            == DecisionSituationType.GROUP_SELECTION
        ):
            length = sum(len(situation.eligibles) for situation in decision_situations)
        return length

class PriorityValueScheme(PhenotypeScheme):
    def __init__(self, decision_situations: List["DecisionSituation"]):
        self.decision_situations = decision_situations
        self.decision_vector_length: int = self._calculate_decision_vector_length(
            decision_situations
        )
        self.PC_assignment_method = None  # TODO: 待填坑

    def encoding(self, decision_situation, log) -> NDArray[np.float16]:
        # TODO: 确保priority value的顺序与decision中的activity-mode pair顺序一致
        # TODO: 检查decision situation中，eligibles都遵循activity-mode的tuple格式
        if decision_situation.decision_type == DecisionSituationType.ORDERING:
            return np.array(
                [
                    log["priority_values"][(activity, mode)]
                    for activity, mode in decision_situation.eligibles
                ],
                dtype=np.float64,
            )

        elif decision_situation.decision_type == DecisionSituationType.GROUP_SELECTION:
            return np.array(
                [
                    log["priority_values"][activity_group]
                    for activity_group in decision_situation.activity_groups
                ],
                dtype=np.float64,
            )

    def _calculate_decision_vector_length(
        self, decision_situations: List["DecisionSituation"]
    ) -> int:
        """计算Priority values scheme 下的decision vector长度
        按照decision situations的类型，可划分为：
        activity ordering：长度等于eligible activity-mode pair的数量
        activity group selection： 长度等于生成的activity groups的数量

        Args:
            decision_situations (List[DecisionSituation]): 某种类型的decision situations

        Returns:
            int: decision vector的长度
        """
        length = 0
        if decision_situations[0].decision_type == DecisionSituationType.ORDERING:
            for situation in decision_situations:
                length += len(situation.eligibles)
        elif (
            decision_situations[0].decision_type
            == DecisionSituationType.GROUP_SELECTION
        ):
            for situation in decision_situations:
                length += len(situation.activity_groups)

        return length

class RankScheme(PhenotypeScheme):
    def __init__(self, decision_situations: List["DecisionSituation"]):
        self.decision_situations = decision_situations
        self.decision_vector_length: int = self._calculate_decision_vector_length(
            decision_situations
        )
        self.PC_assignment_method = None  # TODO: 待填坑
        from dynamicRCPSP.simulator.surrogate_numba_func import rankdata
        self.rank_func = rankdata

    def encoding(self, decision_situation, log) -> NDArray[np.float16]:
        
        # TODO: 将priority value转换为rank value
        if decision_situation.decision_type == DecisionSituationType.ORDERING:
            return self.rank_func(np.array(
                [
                    log["priority_values"][(activity, mode)]
                    for activity, mode in decision_situation.eligibles
                ],
                dtype=np.float64,
            ))

        elif decision_situation.decision_type == DecisionSituationType.GROUP_SELECTION:
            return self.rank_func(np.array(
                [
                    log["priority_values"][activity_group]
                    for activity_group in decision_situation.activity_groups
                ],
                dtype=np.float64,
            ))

    def _calculate_decision_vector_length(
        self, decision_situations: List["DecisionSituation"]
    ) -> int:
        """计算Priority values scheme 下的decision vector长度
        按照decision situations的类型，可划分为：
        activity ordering：长度等于eligible activity-mode pair的数量
        activity group selection： 长度等于生成的activity groups的数量

        Args:
            decision_situations (List[DecisionSituation]): 某种类型的decision situations

        Returns:
            int: decision vector的长度
        """
        length = 0
        if decision_situations[0].decision_type == DecisionSituationType.ORDERING:
            for situation in decision_situations:
                length += len(situation.eligibles)
        elif (
            decision_situations[0].decision_type
            == DecisionSituationType.GROUP_SELECTION
        ):
            for situation in decision_situations:
                length += len(situation.activity_groups)

        return length



class PhenotypeSchemeCombination(dict, PhenotypeScheme):
    def __init__(
        self,
        simulator: GroupSelectionDynamicSimulator,
        compile_func: callable,
        PCVectorFormat: Union[PCVectorFormatEnum, str] = 'COMBINED',
        decision_dependence: Union[DecisionSituationApplyingMode, str]='DEPENDENT',
        **schemes: Dict[Union[str, "DecisionSituationType"], PhenotypeScheme],
    ):
        """组合表型方案
        为不同的decision situation type指定不同的表型编码方案
        例如，ordering decision使用PriorityValueScheme进行编码
        group selection decision使用ReferencePhenotypeScheme进行编码
        """
        dict.__init__(self)
        PhenotypeScheme.__init__(self, simulator=simulator, compile_func=compile_func)
        # 检查schemes的合法性
        for decision_situation_type, scheme in schemes.items():
            if isinstance(decision_situation_type, str):
                decision_situation_type = DecisionSituationType(decision_situation_type)
            if decision_situation_type not in DecisionSituationType:
                raise ValueError(
                    f"Invalid decision situation type: {decision_situation_type}"
                )
            if not isinstance(scheme, PhenotypeScheme):
                raise ValueError(
                    f"Scheme for decision situation type {decision_situation_type} is not a PhenotypeScheme"
                )
            self[decision_situation_type] = scheme

            self.decision_vector_length_by_type: dict["DecisionSituationType", int] = {
                dst: scheme.decision_vector_length for dst, scheme in self.items()
            }
            self.decision_vector_length_total: int = sum(
                self.decision_vector_length_by_type.values()
            )
        PCVectorFormat = PCVectorFormatEnum(PCVectorFormat.upper()) if isinstance(PCVectorFormat, str) else PCVectorFormat
        if isinstance(decision_dependence, str):
            decision_dependence = DecisionSituationApplyingMode(decision_dependence.upper())
        match decision_dependence:
            case DecisionSituationApplyingMode.INDEPENDENT:
                self.PC_assignment_method = partial(simulator.assign_PC_on_separate_decision_situations, vector_format=PCVectorFormat)
            case DecisionSituationApplyingMode.DEPENDENT:
                self.PC_assignment_method = partial(simulator.assign_PC_on_consecutive_decision_situations, vector_format=PCVectorFormat)


    def encoding(self, decision_situation, decision):
        scheme = self.get(decision_situation.decision_type, None)
        if scheme is None:
            raise ValueError(
                f"No scheme found for decision situation type: {decision_situation.decision_type}"
            )
        return scheme.encoding(decision_situation, decision)

    def update_decision_vector_length(
        self,
        decision_situations_with_types: Dict[
            Union["DecisionSituationType"], List["DecisionSituation"]
        ],
    ):
        total_length = 0
        for decision_type, situations in decision_situations_with_types.items():
            total_length += self[decision_type].calculate_decision_vector_length(
                situations
            )
            self.decision_vector_length_by_type[decision_type] = self[
                decision_type
            ].calculate_decision_vector_length(situations)
        self.decision_vector_length_total = total_length
        return self.decision_vector_length_by_type


class DecisionSituation:
    def __init__(
        self,
        decision_type: Union[str, "DecisionSituationType"],
        current_time: int,
        eligibiles: List[Tuple],
        instance: any,
        resource_avail_in_time: np.ndarray,
        active: set,
        queued: set,
        completed: set,
        dynamic_cpm: dict,
        activity_groups: list[tuple] = None,
    ):
        if isinstance(decision_type, str):
            decision_type = DecisionSituationType(decision_type)
        self.decision_type: Union[str, DecisionSituationType] = decision_type
        self.current_time: int = int(current_time)
        self.eligibles: List[Tuple[int, int, int, int]] = list(eligibiles)
        self.eligible_size: int = len(self.eligibles)
        self.instance: any = instance
        self.resource_avail_in_time: np.ndarray = resource_avail_in_time.copy()
        self.active: set = set(active)
        self.queued: set = set(queued)
        self.completed: set = set(completed)
        self.dynamic_cpm: dict = dict(dynamic_cpm)
        self.activity_groups: list[tuple] = activity_groups

    def __repr__(self):
        if self.decision_type == DecisionSituationType.ORDERING:
            return f"{self.decision_type}, time={self.current_time}, {self.eligible_size} activity-mode pairs"
        elif self.decision_type == DecisionSituationType.GROUP_SELECTION:
            return f"{self.decision_type}, time={self.current_time}, {self.eligible_size} activity-mode pairs, {len(self.activity_groups)} activities, {len(self.activity_groups)} candidate groups"


class NearestNeighborSurrogateModel:
    def __init__(self, distance_name="pearson", fast: bool = False):
        self.X_train: numba.typed.List = None
        self.y_train: np.ndarray = None
        self._distance_func: callable[[np.ndarray, np.ndarray], float] = None
        self._accumulate_func: callable = None
        self._predict_fitness_func: callable = None

        match distance_name:
            case "rank_diff":
                if fast:
                    from dynamicRCPSP.simulator.surrogate_numba_func import (
                        l1_rank_distance,
                        non_pair_wise_accumulate_numba,
                        predict_fitness_from_a_decision_vector_numba,
                    )
                    self._distance_func = l1_rank_distance
                    self._accumulate_func = non_pair_wise_accumulate_numba
                    self._predict_fitness_func = (
                        predict_fitness_from_a_decision_vector_numba
                    )
                else:
                    self._distance_func = NearestNeighborSurrogateModel._l1_rank_distance
                    self._accumulate_func = (
                        NearestNeighborSurrogateModel.non_pair_wise_accumulate
                    )
                    self._predict_fitness_func = (
                        self._predict_fitness_from_a_decision_vector
                    )
            case "random":
                self._predict_fitness_func = self._random_predict_fitness
            case _:
                raise ValueError(f"Unsupported distance function: {distance_name}")

    def fit(self, evaluated_GPIndividuals: List["MultiPrimitiveTree"]):

        number_of_ind = len(evaluated_GPIndividuals)
        self.X_train = numba.typed.List()
        self.y_train = np.zeros(number_of_ind, dtype=np.float64)
        concated_vector = (
            True
            if isinstance(evaluated_GPIndividuals[0].decision_vector, np.ndarray)
            else False
        )
        for idx in range(number_of_ind):
            if concated_vector:
                self.X_train.append(evaluated_GPIndividuals[idx].decision_vector)
            else:
                self.X_train.append(
                    numba.typed.List(evaluated_GPIndividuals[idx].decision_vector)
                )
            self.y_train[idx] = evaluated_GPIndividuals[idx].fitness.values[0]

    def _predict_fitness_from_a_decision_vector(
        self,
        accumulate_func: callable,
        distance_func: callable,
        x_target: Union[np.ndarray, numba.typed.List[np.ndarray]],
        X_train: numba.typed.List[Union[np.ndarray, numba.typed.List[np.ndarray]]],
        y_train: np.ndarray,
    ):
        distances = [
            accumulate_func(distance_func, x_target, x_train) for x_train in X_train
        ]
        if np.all(np.isinf(distances)):
            return (np.inf,)
        neighbor_index = np.nanargmin(distances)
        neighbor_label = y_train[neighbor_index]

        return (neighbor_label,)
    
    def _random_predict_fitness(       
        self,
        accumulate_func: callable,
        distance_func: callable,
        x_target: Union[np.ndarray, numba.typed.List[np.ndarray]],
        X_train: numba.typed.List[Union[np.ndarray, numba.typed.List[np.ndarray]]],
        y_train: np.ndarray,):
        
        return (y_train[np.random.randint(0, len(y_train))] ,)

    def predict_fitness_from_a_GPIndividual(self, individual: "MultiPrimitiveTree"):
        return self._predict_fitness_func(
            accumulate_func=self._accumulate_func,
            distance_func=self._distance_func,
            x_target=individual.decision_vector,
            X_train=self.X_train,
            y_train=self.y_train,
        )

    def return_X_train_python_list(self):
        new_X_train = []
        for ins in self.X_train:
            new_seq = []
            for seq in ins:
                new_seq.append(seq)
            new_X_train.append(new_seq)
        return new_X_train

    def predict_fitness_from_multiple_GPIndividuals(
        self, GPIndividuals: Union["MultiPrimitiveTree", List["MultiPrimitiveTree"]]
    ) -> None:
        if GPIndividuals is not list:
            GPIndividuals = [GPIndividuals]
        for individual in GPIndividuals:
            individual.fitness = self._predict_fitness_func(individual.decision_vector)

        return None
    
    def pairwise_distance_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the pairwise distance matrix for a list of GP individuals based on their decision vectors.
        
        :param self: The instance of the NearestNeighborSurrogateModel class.
        :param GPIndividuals: A single GP individual or a list of GP individuals.
        :type GPIndividuals: Union["MultiPrimitiveTree", List["MultiPrimitiveTree"]]
        :return: Pairwise distance matrix between the decision vectors of the GP individuals.
        :rtype: ndarray
        """
        n = len(X)
        concated_vector = (
            False
            if X[0].dtype == object
            else True
        )
        transformed_X = []
        for idx in range(n):
            if concated_vector:
                transformed_X.append(X[idx])
            else:
                transformed_X.append(
                    numba.typed.List(X[idx])
                )
        X = transformed_X
        distance_matrix = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                distance = self._accumulate_func(
                    self._distance_func, X[i], X[j]
                )
                distance_matrix[i, j] = distance
                distance_matrix[j, i] = distance
        return distance_matrix
    
    @staticmethod
    def pairwise_simple_sum(distance_func, a, b):
        """Summaries the pairwise similarity scores across various situations.

        Args:
            distance_func (callable): distance metric function
            a (typed.List[np.ndarray]): A list of arrays. The number of arrays indicates the number of situations.
            b (typed.List[np.ndarray]): Another list of arrays

        Returns:
            float: Average similarity score across all situations
        """
        sum = 0
        for i in range(len(a)):
            distance = distance_func(a[i], b[i])
            if not np.isnan(distance):
                sum += distance
        return sum

    @staticmethod
    def pairwise_accumulate(distance_func, a, b):
        """Summaries the pairwise similarity scores across various situations.

        Args:
            distance_func (callable): distance metric function
            a (typed.List[np.ndarray]): A list of arrays. The number of arrays indicates the number of situations.
            b (typed.List[np.ndarray]): Another list of arrays

        Returns:
            float: Average similarity score across all situations
        """
        sum = 0
        count = 0
        for i in range(len(a)):
            corr, _ = distance_func(a[i], b[i])

            if not np.isnan(corr):
                sum += (1 - corr) / 2
                count += 1
        distance = sum / count if count > 0 else np.inf
        return distance

    @staticmethod
    def non_pair_wise_accumulate(
        distance_func,
        a: list[np.ndarray],
        b: list[np.ndarray],
    ):
        """Calculate the distance between two samples directly.
        Args:
            distance_func (callable): distance metric function
            a (np.ndarray): First sample array
            b (np.ndarray): Second sample array
        Returns:
            float: Distance between the two samples
        """

        return distance_func(a, b)

    @staticmethod
    def remove_duplicates(
        GPIndividuals: List["MultiPrimitiveTree"],
    ) -> List["MultiPrimitiveTree"]:
        """移除决策向量重复的个体
        Args:
            GPIndividuals (List["MultiPrimitiveTree"]): _description_
        Returns:
            List["MultiPrimitiveTree"]: _description_
        """
        if len(GPIndividuals) == 0:
            return []
        if isinstance(GPIndividuals[0].decision_vector, List):
            all_vectors = np.array(
                [
                    np.concatenate(individual.decision_vector)
                    for individual in GPIndividuals
                ]
            )
        elif isinstance(GPIndividuals[0].decision_vector, np.ndarray):
            all_vectors = np.array(
                [individual.decision_vector for individual in GPIndividuals]
            )
        else:
            raise ValueError("Unsupported decision vector type.")
        _, unique_indices = np.unique(all_vectors, axis=0, return_index=True)
        unique_individuals = [GPIndividuals[i] for i in sorted(unique_indices)]
        return unique_individuals
    
    @staticmethod
    def _l1_rank_distance(a:np.ndarray, b:np.ndarray):
        return np.sum(np.abs(a-b))
    
    @staticmethod
    def kendall_tau_distance(a:np.ndarray, b:np.ndarray): 
        """计算Kendall Tau距离，表示两个排序之间的不一致程度。

        Args:
            a (np.ndarray): 第一个排序数组。
            b (np.ndarray): 第二个排序数组。
        Returns:
            int: Kendall Tau距离，表示不一致的对数。
        """
        n = len(a)
        discordant_pairs = 0
        for i in range(n):
            for j in range(i + 1, n):
                if (a[i] - a[j]) * (b[i] - b[j]) < 0:
                    discordant_pairs += 1
        return discordant_pairs

    @staticmethod
    def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate the Euclidean distance between two samples.
        The built-in euclidean distance function from numpy is fast enough, no need to implement a numba version

        Args:
            a (np.ndarray): First sample array
            b (np.ndarray): Second sample array

        Returns:
            float: Euclidean distance between the two samples
        """
        return np.linalg.norm(a - b)


if __name__ == "__main__":
    # An example of using the GroupSelectionDynamicSimulator
    import random

    from dynamicRCPSP.problem.rcpsp_parser import parse_file

    random.seed(0)
    np.random.seed(0)
    # load instance and sampled duration
    instance_files: list[str] = [
        # "discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/R4-1/HL/1/Pat1.rcp.emm"
        # "discrete_optimization_data/sm/self_defined/J100/R4-0.5/ML/1/Pat1.rcp.emm"
        # "discrete_optimization_data/sm/self_defined/J100/R4-0.5/ML/1/Pat1.rcp.emm"
        # "discrete_optimization_data/mm/MMLIB/MMLIB50/J501_1.mm"
        "discrete_optimization_data/mm/MMLIB/group_dataset/J30/R4-1/HL/1/Pat1.rcp.emm"
    ]

    instance = parse_file(instance_files[0])
    import pickle

    sampled_duration = pickle.load(
        open(
            # "discrete_optimization_data/mm/MMLIB/self_defined_ver2.0/R4-1/HL/1/Uniform.pkl",
            # "discrete_optimization_data/sm/self_defined/J100/R4-0.5/ML/1/Uniform.pkl",
            "discrete_optimization_data/mm/MMLIB/group_dataset/J30/R4-1/HL/1/Uniform.pkl",
            "rb",
        )
    )

    simulator = GroupSelectionDynamicSimulator(
        eligible_option="ndelay",
        activity_ordering_method="knee",
        group_selection_method="tree_enumeration",
        group_remove_subsets=True,
    )

    activity_ordering_rule = simulator.feature_late_start
    activity_group_selection_rule = simulator.feature_group_duration
    # Wrap the heuristics functions with partial
    from functools import partial

    activity_ordering_func = partial(
        simulator.activity_subset_selection_handler,
        order_func=activity_ordering_rule,
    )
    activity_group_selection_func = partial(
        simulator.activity_group_selection_handler,
        priority_func=activity_group_selection_rule,
    )
    # Solve the instance
    makespan = simulator.buildSolution(
        instance,
        activity_subset_selection_func=activity_ordering_func,
        activity_group_selection_func=activity_group_selection_func,
        record_decision_situations=True,
    )
    print(f"Makespan: {makespan}")
