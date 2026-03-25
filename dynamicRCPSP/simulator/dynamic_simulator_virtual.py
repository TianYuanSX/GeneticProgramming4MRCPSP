import networkx
from typing import Dict, List, Set, Hashable, Tuple, Union
import time

import numpy as np


from discrete_optimization.rcpsp.rcpsp_solution import RCPSPSolution
from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
from dynamicRCPSP.problem.rcpsp_solution import RCPSPSolution
from dynamicRCPSP.simulator.base_simulator import FeatureEnum, Simulator, EligbleOptionEnum

# typing
ACTIVITY = int
DURATION = int
MODE = int
START_TIME = int
FINISH_TIME = int
PRIORITY = float

if __debug__:
    from dynamicRCPSP.utils.logger import get_simulation_logger

    logger = get_simulation_logger()


class DynamicSimulator(Simulator):
    def updateStatus(self, activeSet, completed, finish_times):
        """Advance to the next decision time point.
           根据activeSet找到finish times中相应的数字，并取出其最小值
           更新active set, complete set，以及当前的时间

        Args:
            time (int): _description_
        """
        finish_times_active = {
            activity_id: finish_times[activity_id] for activity_id in activeSet
        }
        min_finish_time = min(finish_times_active.values())

        min_activity_ids = [
            activity_id
            for activity_id, finish_time in finish_times_active.items()
            if finish_time == min_finish_time
        ]

        for activity_id in min_activity_ids:
            activeSet.remove(activity_id)
            completed.add(activity_id)
        self.current_time = min_finish_time

    def updateEligible(
        self, current_time, ndelay_factor: float = 0.0, non_delay_only=False
    ):
        """Update the eligible set based on the current time and the completion of the activities.
        ndelay_factor: the factor to determine the threshold of the minimum start time, range from 0 to 1
        """
        eligible = list()
        unscheduled = (
            self.rcpsp_problem.tasks_set
            - self.active
            - self.completed
            - set([x[0] for x in self.queued])
            - set([x[0] for x in self.start_now])
        )
        max_start_time = 0
        max_non_delay_finish_time = 0
        self.minimum_start_time.clear()
        for activity in unscheduled:
            if self.rcpsp_problem.graph.predecessors_dict[activity] <= self.completed:
                for mode in self.rcpsp_problem.mode_details[activity].keys():
                    start = self.earliestStart(
                        current_time, activity, mode, enable_virtual_mode=True
                    )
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
        if non_delay_only:
            return [x for x in eligible if x[2] <= current_time]
    
        if self.eligible_option == EligbleOptionEnum.All:
            result = eligible
        elif self.eligible_option == EligbleOptionEnum.Expanded:
            result = [x for x in eligible if x[3] <= max_non_delay_finish_time]
        elif self.eligible_option == EligbleOptionEnum.Ndelay:
            result = [x for x in eligible if x[2] <= current_time]
        return result

        if non_delay_only:
            ndelay_factor = 0.0
        if ndelay_factor == 1.0:
            result  = [x for x in eligible if x[3] <= max_non_delay_finish_time]
            # result = eligible
        elif ndelay_factor == 0.0:
            result = [x for x in eligible if x[2] <= current_time]
        else:
            raise ValueError()
        if __debug__:
            logger.info(f"Eligibles: {result}, {non_delay_only=}reduced: {set(eligible) - set(result)}")
        return result


    def scheduleActivity(
        self,
        activity: ACTIVITY,
        mode: MODE,
        start_time,
        sampled_duration: dict[ACTIVITY, Dict[MODE, DURATION]],
        enable_virtual_mode: bool = False,
    ):
        """安排activity在mode下的开始时间，同时更新资源的可用性"""
        # update resource availability
        resource_req = self.rcpsp_problem.mode_resources_matrix[activity][mode].reshape(
            -1, 1
        )
        if enable_virtual_mode:
            duration = self.rcpsp_problem.mode_details[activity][mode][
                "duration"
            ]  # use standard duration
            self.virtual_resource_avail[
                :, start_time : start_time + duration
            ] -= resource_req
        else:
            duration = sampled_duration[activity][mode]
            self.actual_duration[activity] = duration
            self.finish_times[activity] = start_time + duration
            self.active.add(activity)
            self.mode_dict[activity] = mode
            self.resource_avail_in_time[
                :, start_time : start_time + duration
            ] -= resource_req

    def earliestStart(
        self,
        from_time: int,
        activity: ACTIVITY,
        mode: MODE,
        enable_virtual_mode: bool = False,
    ):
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
        if enable_virtual_mode:
            result: np.array = self.virtual_resource_avail - resource_req
        else:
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
        for activity, mode, expected_start in scheduled:
            actual_start = self.earliestStart(
                self.current_time, activity, mode, enable_virtual_mode=False
            )
            if actual_start <= current_time:
                scheduled.remove((activity, mode, expected_start))
                return (activity, mode)
        return None

    def _compute_dynamic_cpm(
        self, precedence_feasible_set: List[Tuple[ACTIVITY, MODE, START_TIME]]
    ):
        """Compute the dynamic CPM for the subproblem"""
        # 只考虑当前时间点下，还没有完成的任务，在计算CPM时，不考虑资源的限制
        from typing import Any
        from discrete_optimization.rcpsp.solver.cpm import CPMObject
        import networkx as nx

        # subproblem指的是还没有完成的任务组成的子图
        precedence_feasible_tasks = list(set([x[0] for x in precedence_feasible_set]))
        if not precedence_feasible_set:
            # if there is no precedence feasible tasks, we can return immediately
            # because no choice can be made
            self.dynamic_cpm = {}
            return
        if len(precedence_feasible_tasks) == 1 and precedence_feasible_tasks[0] == self.rcpsp_problem.sink_task:
            # if there is no direct successors, this project is to be completed, we can return immediately
            self.dynamic_cpm = {
                self.rcpsp_problem.sink_task: CPMObject(self.current_time, self.current_time, self.current_time, self.current_time) 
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
        if self.rcpsp_problem.sink_task in self.completed:
            return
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
        # cpm_nodes[self.rcpsp_problem.sink_task]._LSD = cpm_nodes[
        #     self.rcpsp_problem.sink_task
        # ]._ESD
        # cpm_nodes[self.rcpsp_problem.sink_task]._LFD = cpm_nodes[
        #     self.rcpsp_problem.sink_task
        # ]._EFD
        # _scheduled = [self.rcpsp_problem.sink_task]
        while len(_scheduled) < subgraph_size:
            _unscheduled = list(set(_subproblem) - set(_scheduled))
            _unscheduled.reverse()
            for i in range(len(_unscheduled)):
                cur_act = _unscheduled[i]
                succ_acts = list(_subgraph.successors(cur_act))
                if set(succ_acts) <= set(_scheduled):
                    min_succ_start_time = 9223372036854775807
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
        if __debug__:
            print(f"{self.current_time=}")
            logging_text = "ACTIVITY: ESD-EFD, LSD-LFD\n"
            for act in cpm_nodes:
                logging_text += f"{act}: {cpm_nodes[act]._ESD}-{cpm_nodes[act]._EFD}, {cpm_nodes[act]._LSD}-{cpm_nodes[act]._LFD}\n"
            print(logging_text)

    def buildSolution(
        self,
        domain: RCPSPModel,
        choose: callable,
        ndelay_factor=1.0,
        sampled_duration: dict[ACTIVITY, Dict[MODE, DURATION]] = None,
        return_solution: bool = False,
        filepath:str=None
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
        self.queued: List[Tuple[ACTIVITY, MODE, START_TIME]] = (
            []
        )  # scheduled but not start
        self.completed: Set[ACTIVITY] = set()  # already completed
        # resource availability in time
        new_horizon = self.rcpsp_problem.horizon * 1
        self.resource_avail_in_time = np.zeros(
            (num_resources, new_horizon + 1), dtype=int
        )
        for res_id, availability in enumerate(domain.resources.values(), start=0):
            self.resource_avail_in_time[res_id, :] = availability
        self.virtual_resource_avail = None
        self.minimum_start_time = {}
        # actual duration
        self.actual_duration = np.zeros(num_tasks + 1, dtype=int)
        # finish time
        self.finish_times = np.zeros(
            num_tasks + 1, dtype=int
        )  # the finish time of each task
        if __debug__:
            import datetime

            logger.info("--------------------------------------")
            logger.info("Record time: %s", datetime.datetime.now())
            logger.info("Instance: %s", domain.file_path)
            schedule_permutation = []
        while len(self.completed) < num_tasks:
            # Go to the next decision time point. Update the active set and completed set
            self.updateStatus(self.active, self.completed, self.finish_times)
            if __debug__:
                logger.info(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
                logger.info(
                    f"Current time={int(self.current_time)}, Active:{self.active}, Queue:{self.queued}, Completed:{self.completed}, Current res:{self.resource_avail_in_time[:, self.current_time]}"
                )
            while next := self.checkScheduledSet(self.current_time, self.queued):
                self.scheduleActivity(
                    next[0],
                    next[1],
                    self.current_time,
                    sampled_duration,
                    enable_virtual_mode=False,
                )
                if __debug__:
                    logger.info(f"Checking scheduled set:{self.queued}")
                    logger.info(
                        f"Activity {next[0]} in mode {next[1]} (Queue set) is scheduled at {self.current_time}"
                    )
                    logger.info("Now active set: %s", self.active)
                    schedule_permutation.append((next[0], next[1]))
            # self.queued.clear() # clear the queue, this set may be updated in the next iteration
            if not len(self.queued):
                # planning phase
                # working on virtual activities
                # update the eligible set
                # according to the current time and current resource availability
                if __debug__:
                    logger.info("---Planning phase---")
                self.start_now = []
                self.virtual_resource_avail = (
                    self.resource_avail_in_time.copy()
                )  # sync the resource availability
                non_delay_only = (
                    False  # indicate whether we only consider non-delay activities
                )
                min_queue_start_time = self.current_time
                while eligibiles := self.updateEligible(
                    self.current_time, ndelay_factor, non_delay_only
                ):
                    self.decision_set = eligibiles
                    act_id, mode_id = choose(self.decision_set)
                    start = self.earliestStart(
                        self.current_time, act_id, mode_id, enable_virtual_mode=True
                    )
                    # it doesn't matter if the activity can start right now
                    # we still schedule it
                    if start <= self.current_time:
                        self.start_now.append((act_id, mode_id, start))
                    else:
                        if self.queued:
                            # calculate the minimum start time in the queue
                            # if the current start time is larger than the minimum start time in the queue
                            # this actvitiy will not be added to the queue, and then we only consider non-delay activities
                            min_queue_start_time = min([x[2] for x in self.queued])
                            if start > min_queue_start_time:
                                if __debug__:
                                    logger.info(f"Current activity {act_id} in mode {mode_id} can start at {start} but the minimum start time in the queue is {min_queue_start_time}, in the following iterations, we only consider non-delay activities")
                                non_delay_only = True
                                continue
                        self.queued.append((act_id, mode_id, start))

                    self.scheduleActivity(
                        act_id,
                        mode_id,
                        start,
                        sampled_duration,
                        enable_virtual_mode=True,
                    )
                    if __debug__:
                        if start <= self.current_time:
                            logger.info(
                                f"Activity {act_id} in mode {mode_id} can start at {start}, go to {self.start_now=}"
                            )
                        else:
                            logger.info(
                                f"Activity {act_id} in mode {mode_id} can start at {start}, go to {self.queued=}"
                            )
                # execution phase
                if __debug__:
                    logger.info("---Execution phase---")
                for entry in self.start_now:
                    self.scheduleActivity(
                        entry[0], # act_id
                        entry[1], # mode_id
                        entry[2], # start_time
                        sampled_duration,
                        enable_virtual_mode=False,
                    )
                    if __debug__:
                        schedule_permutation.append(self.start_now)
                        logger.info(
                            f"Activity {entry[0]} in mode {entry[1]} starts at {entry[2]}"
                        )

        if __debug__:
            logger.info(f"Finish time: {int(max(self.finish_times))}")
            logger.info(f"Schedule permutation: {schedule_permutation}")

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
                resource_avail_in_time=np.copy(self.resource_avail_in_time[:,:self.current_time]),
            )
            assert self.rcpsp_problem.satisfy(
                rcpsp_sol
            ), "The solution is not feasible!"
            return int(max(self.finish_times)), rcpsp_sol
        else:
            return int(max(self.finish_times))  # return makespan

    def choose(
        self,
        eligibles: List[Tuple[ACTIVITY, MODE, START_TIME]],
        priority_func: callable,
        mode_func: callable,
        priority_extre: str = "min",
        mode_extre: str = "min",
    ) -> Union[int, int]:
        """Choose the activity and mode based on the priority function and mode function.
        eligibles: List of tuples (activity, mode, start_time, finish_time)
        priority_func: function to calculate the priority value
        mode_func: function to calculate the mode value
        priority_extre: "min" or "max", whether to choose the minimum or maximum
        mode_extre: "min" or "max", whether to choose the minimum or maximum
        """
        if len(eligibles) == 1:
            # if there is only one eligible activity, return it directly
            act_id, mode_id, start_time, _ = eligibles[0]
            if __debug__:
                logger.info(f"Only one eligible activity: {act_id}, mode: {mode_id}")
            return act_id, mode_id
        priority_values: Dict[Hashable, Tuple[int]] = {}
        eligibles.sort(key=lambda x: x[0])
        for act, m, start_time, _ in eligibles:
            self.cur_act, self.cur_mode = act, m
            priority_values[(act, m)] = priority_func()
        if priority_extre == "min":
            act_id, mode_id = min(priority_values, key=priority_values.get)
        elif priority_extre == "max":
            act_id, mode_id = max(priority_values, key=priority_values.get)
        else:
            raise ValueError(
                f"priority_extre could be either 'min' or 'max', but not {priority_extre}"
            )
        if __debug__:
            priority_values_str = {
                choice: int(
                    priority_values[choice]
                )  # convert numpy.int64 to int, np.int64(xxx) will not be shown in the log
                for choice in priority_values
            }
            logger.info(f"Priority values: {priority_values_str}")
            logger.info(f"Chosen activity: {act_id}, mode: {mode_id}")
        return act_id, mode_id

