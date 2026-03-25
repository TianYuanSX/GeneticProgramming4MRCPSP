from enum import Enum
from typing import Any, Dict, Optional, Union
from abc import abstractmethod

from discrete_optimization.generic_rcpsp_tools.typing import ANY_RCPSP
from discrete_optimization.rcpsp.rcpsp_solution import RCPSPSolution
from discrete_optimization.rcpsp.solver.cpm import CPMObject
from dynamicRCPSP.problem.rcpsp_model import RCPSPModel
import numpy as np


class SimulatorEnum(Enum):
    Immediate_break = "immediate_break"
    Two_phase = "two_phase"
    Group = "group"


class EligbleOptionEnum(Enum):
    All = "all"
    Expanded = "expanded"
    Ndelay = "ndelay"


# strong-type
simulator_status = type("simulator_status", (), {})
percentage_value = type("percentage_value", (), {})
priority_value = type("priority_value", (), {})


# operators
def protected_div(left, right):
    if right != 0.0:
        return left / right
    else:
        return 1.0


def max_operator(left, right):
    def max_():
        return np.maximum(left(), right())

    return max_


def min_operator(left, right):
    def min_():
        return np.minimum(left(), right())

    return min_


# def min_operator(value1, value2):
#     """
#     Returns the minimum of value1 and value2.
#     If both are vectors, returns the element-wise minimum vector.
#     If one is a scalar and the other is a vector, returns the minimum scalar.
#     If both are scalars, returns the minimum scalar.
#     """
#     def min_():
#         val1 = value1()
#         val2 = value2()

#         if isinstance(val1, np.ndarray) and isinstance(val2, np.ndarray):
#             return np.minimum(val1, val2)
#         elif isinstance(val1, np.ndarray) or isinstance(val2, np.ndarray):
#             return min(np.min(val1), np.min(val2))
#         else:
#             return min(val1, val2)

#     return min_


# def neg_operator(terminal):
#     def negative():
#         return -terminal()

#     return negative


# def abs_operator(terminal):
#     def abs_():
#         return abs(terminal())

#     return abs_


def neg_operator(terminal):
    """
    Numpy implementation of the negation operator.
    """

    def negative():
        return np.negative(terminal())

    return negative


def abs_operator(terminal):
    """
    Numpy implementation of the abs operator.
    """

    def abs_():
        return np.abs(terminal())

    return abs_


def add_operator(left, right):
    def add():
        return left() + right()

    return add


def sub_operator(left, right):
    def sub():
        return left() - right()

    return sub


def mul_operator(left, right):
    def mul():
        return left() * right()

    return mul


def protected_div_operator(left, right):
    def protected_div():
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.divide(left(), right())
            result = np.nan_to_num(result, nan=1.0, posinf=1.0, neginf=1.0)
            return result

    return protected_div


def agg_min(vector: np.array):
    def min_():
        if type(vector()) == int:
            return vector()
        return np.min(vector())

    return min_


def agg_max(vector: np.array):
    def max_():
        if type(vector()) == int:
            return vector()
        return np.max(vector())

    return max_


def agg_sum(vector: np.array):
    def sum_():
        if type(vector()) == int:
            return vector()
        return np.sum(vector())

    return sum_


def agg_mean(vector: np.array):
    def mean_():
        if type(vector()) == int:
            return vector()
        return np.mean(vector())

    return mean_


def if_then_else(condition, output1, output2):
    def if_then_else_():
        if condition():
            return output1()
        else:
            return output2()

    return if_then_else_


def return_10_percent():
    return 0.1


def return_20_percent():
    return 0.2


def return_30_percent():
    return 0.3


def return_40_percent():
    return 0.4


def return_50_percent():
    return 0.5


def return_60_percent():
    return 0.6


def return_70_percent():
    return 0.7


def return_80_percent():
    return 0.8


def return_90_percent():
    return 0.9


def greater_equal_than(left, right):
    def greater_equal_than_():
        return left() >= right()

    return greater_equal_than_


def less_equal_than(left, right):
    def less_equal_than_():
        return left() <= right()

    return less_equal_than_


class DecisionTypeEnum(Enum):
    ACTIVITY_THEN_MODE = "activity_first"
    MODE_THEN_ACTIVITY = "mode_first"
    SIMULTANEOUS = "simultaneous"


class FeatureEnum(Enum):
    # static CPM feature
    EARLIEST_START_DATE = "ES"
    EARLIEST_FINISH_DATE = "EF"
    LATEST_START_DATE = "LS"
    LATEST_FINISH_DATE = "LF"
    TASK_DURATION = "task_duration"
    # dynamic CPM feature
    DYNAMIC_EARLIEST_START_DATE = "ES_d"
    DYNAMIC_EARLIEST_FINISH_DATE = "EF_d"
    DYNAMIC_LATEST_START_DATE = "LS_d"
    DYNAMIC_LATEST_FINISH_DATE = "LF_d"
    DYNMAIC_SLACK = "slack"
    DYNAMIC_EARLIEST_FEASIBLE_FINISH_TIME = "EFFT"  # Lova 2007, Multi-mode RCPSP ...
    DYNAMIC_LATEST_START_AND_FINISH_TIME = "LSTLFT"  # Lova 2007, multi-mode RCPSP ...
    FINISH_TIME_FROM_NOW = "FTFN"
    # time related features
    CURRENT_TIME = "CT"
    TIME_TO_WAIT = "TTW"
    # Resourc related features
    GREATEST_RANK_POSITIONAL_WEIGHT = "GRPW"
    GREATEST_RANK_POSITIONAL_WEIGHT_ALL = "GRPW_all"
    GREATEST_RESOURCE_DEMAND = "GRD"
    TOTAL_PREDECESSOR_COUNT = "TPC"
    IMMEDIATE_PREDECESSOR_COUNT = "PC"
    TOTAL_SUCCESSOR_COUNT = "TSC"
    IMMEDIATE_SUCCESSOR_COUNT = "SC"
    RESOURCE_REQUIRED = "RR"
    AVG_TASK_DURATION = "avg_task_duration"
    MAX_TASK_DURATION = "max_task_duration"
    MIN_TASK_DURATION = "min_task_duration"
    OPTIMISTIC_TASK_DURATION = "opt_task_duration"
    PESSIMISTIC_TASK_DURATION = "pes_task_duration"
    AVG_RESOURCE_REQUIREMENT = "avg_RReq"
    MAX_RESOURCE_REQUIREMENT = "max_RReq"
    MIN_RESOURCE_REQUIREMENT = "min_RReq"
    AVG_RESOURCE_REQUIREMENT_ACROSS_MODES = "avg_RReq_m"
    MAX_RESOURCE_REQUIREMENT_ACROSS_MODES = "max_RReq_m"
    MIN_RESOURCE_REQUIREMENT_ACROSS_MODES = "min_RReq_m"
    AVG_RESOURCE_CAPACITY = "avg_ResCap"
    MAX_RESOURCE_CAPACITY = "max_ResCap"
    MIN_RESOURCE_CAPACITY = "min_ResCap"
    DYNAMIC_AVG_RESOURCE_CAPACITY = "avg_ResCap_d"
    DYNAMIC_MAX_RESOURCE_CAPACITY = "max_ResCap_d"
    DYNAMIC_MIN_RESOURCE_CAPACITY = "min_ResCap_d"
    DYNAMIC_RESOURCE_CAPACITY_VECTOR = "ResCap_d_v"
    RESOURCE_REQUIREMENT_VECTOR = "RReq_v"
    RESOURCE_REQUIRED_VECTOR = "RR_v"
    RESOURCE_REMAINING_VECTOR = "RRem_v_d"
    DYNAMIC_MIN_RESOURCE_REMAINING = "min_RRem_d"
    DYNAMIC_MAX_RESOURCE_REMAINING = "max_RRem_d"
    DYNAMIC_AVG_RESOURCE_REMAINING = "avg_RRem_d"
    STATUS_AVG_RESOURCE_AVAILABILITY_RATIO = "avg_RAvailRatio"
    STATUS_MIN_RESOURCE_AVAILABILITY_RATIO = "min_RAvailRatio"
    STATUS_MAX_RESOURCE_AVAILABILITY_RATIO = "max_RAvailRatio"

    GROUP_EARLIEST_START_DATE = "g_ES_d"
    GROUP_EARLIEST_FINISH_DATE = "g_EF_d"
    GROUP_LATEST_START_DATE = "g_LS_d"
    GROUP_LATEST_FINISH_DATE = "g_LF_d"
    GROUP_SLACK = "g_slack"
    GROUP_DURATION = "g_task_duration"
    GROUP_OPTIMISTIC_TASK_DURATION = "g_opt_task_duration"
    GROUP_PESSIMISTIC_TASK_DURATION = "g_pes_task_duration"
    GROUP_GREATEST_RANK_POSITIONAL_WEIGHT = "g_GRPW"
    GROUP_GREATEST_RANK_POSITIONAL_WEIGHT_ALL = "g_GRPW_all"
    GROUP_TOTAL_PREDECESSOR_COUNT = "g_TPC"
    GROUP_IMMEDIATE_PREDECESSOR_COUNT = "g_PC"
    GROUP_TOTAL_SUCCESSOR_COUNT = "g_TSC"
    GROUP_IMMEDIATE_SUCCESSOR_COUNT = "g_SC"
    GROUP_RESOURCE_REQUIRED = "g_RR"
    GROUP_GREATEST_RESOURCE_DEMAND = "g_GRD"
    GROUP_AVG_RESOURCE_REQUIREMENT = "g_avg_RReq"
    GROUP_MAX_RESOURCE_REQUIREMENT = "g_max_RReq"
    GROUP_MIN_RESOURCE_REQUIREMENT = "g_min_RReq"
    GROUP_MAX_RESOURCE_REMAINING = "g_max_RRem_d"
    GROUP_MIN_RESOURCE_REMAINING = "g_min_RRem_d"
    GROUP_AVG_RESOURCE_REMAINING = "g_avg_RRem_d"
    CONSTANT_ONE = "c_ONE"


def multiply_with_resource_vector(func):
    def wrapper(self, *args, **kwargs):
        # 获取原始返回值
        original_value = func(*args, **kwargs)
        # 获取resource requirement vector
        resource_vector = self.feature_resource_required_vector()
        # 计算乘积
        result = original_value * resource_vector
        return result

    return wrapper


class Simulator(object):

    def __init__(self, eligible_option: Union[str, EligbleOptionEnum]) -> None:
        self.rcpsp_problem: RCPSPModel = None
        self.type = None
        self.eligibles = None
        self.cur_act = None
        self.cur_mode = None
        self.decision_round = None
        self.cur_combination = None

        self.cache_enabled = True
        self.cached_data:dict = None

        self.dynamic_cpm: Dict[Any, CPMObject] = None
        if isinstance(eligible_option, EligbleOptionEnum):
            self.eligible_option = eligible_option
        else:
            self.eligible_option = EligbleOptionEnum(eligible_option)
        self.feature_function_map = {
            FeatureEnum.EARLIEST_START_DATE: self.feature_early_start,
            FeatureEnum.EARLIEST_FINISH_DATE: self.feature_early_finish,
            FeatureEnum.LATEST_START_DATE: self.feature_late_start,
            FeatureEnum.LATEST_FINISH_DATE: self.feature_late_finish,
            FeatureEnum.DYNAMIC_EARLIEST_START_DATE: self.feature_dynamic_earliest_start,
            FeatureEnum.DYNAMIC_EARLIEST_FINISH_DATE: self.feature_dynamic_earliest_finish,
            FeatureEnum.DYNAMIC_LATEST_START_DATE: self.feature_dynamic_late_start,
            FeatureEnum.DYNAMIC_LATEST_FINISH_DATE: self.feature_dynamic_late_finish,
            FeatureEnum.DYNMAIC_SLACK: self.feature_dynamic_slack,
            FeatureEnum.DYNAMIC_EARLIEST_FEASIBLE_FINISH_TIME: self.heuristic_earliest_feasible_finish_time,
            FeatureEnum.TASK_DURATION: self.feature_duration,
            FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT: self.feature_greatest_rank_positional_weight,
            FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT_ALL: self.feature_greatest_rank_positional_weight_all,
            FeatureEnum.GREATEST_RESOURCE_DEMAND: self.feature_greatest_resource_demand,
            FeatureEnum.TOTAL_PREDECESSOR_COUNT: self.feature_total_predecessor_count,
            FeatureEnum.IMMEDIATE_PREDECESSOR_COUNT: self.feature_immediate_predecessor_count,
            FeatureEnum.TOTAL_SUCCESSOR_COUNT: self.feature_total_successor_count,
            FeatureEnum.IMMEDIATE_SUCCESSOR_COUNT: self.feature_immediate_successor_count,
            FeatureEnum.RESOURCE_REQUIRED: self.feature_resources_required,
            FeatureEnum.AVG_RESOURCE_REQUIREMENT: self.feature_avg_resource_requirement,
            FeatureEnum.MAX_RESOURCE_REQUIREMENT: self.feature_max_resource_requirement,
            FeatureEnum.MIN_RESOURCE_REQUIREMENT: self.feature_min_resource_requirement,
            FeatureEnum.AVG_RESOURCE_CAPACITY: self.feature_avg_resource_capacity,
            FeatureEnum.MAX_RESOURCE_CAPACITY: self.feature_max_resource_capacity,
            FeatureEnum.MIN_RESOURCE_CAPACITY: self.feature_min_resource_capacity,
            FeatureEnum.AVG_TASK_DURATION: self.feature_average_duration,
            FeatureEnum.MAX_TASK_DURATION: self.feature_max_duration,
            FeatureEnum.MIN_TASK_DURATION: self.feature_min_duration,
            FeatureEnum.OPTIMISTIC_TASK_DURATION: self.feature_opt_duration,
            FeatureEnum.PESSIMISTIC_TASK_DURATION: self.feature_pes_duration,
            FeatureEnum.AVG_RESOURCE_REQUIREMENT_ACROSS_MODES: self.feature_avg_resource_requirement_across_modes,
            FeatureEnum.MAX_RESOURCE_REQUIREMENT_ACROSS_MODES: self.feature_max_resource_requirement_across_modes,
            FeatureEnum.MIN_RESOURCE_REQUIREMENT_ACROSS_MODES: self.feature_min_resource_requirement_across_modes,
            FeatureEnum.DYNAMIC_LATEST_START_AND_FINISH_TIME: self.heuristic_latest_start_and_finish_time,
            FeatureEnum.CURRENT_TIME: self.feature_current_time,
            FeatureEnum.TIME_TO_WAIT: self.feature_time_to_wait,
            FeatureEnum.FINISH_TIME_FROM_NOW: self.feature_finish_time_from_now,
            FeatureEnum.DYNAMIC_AVG_RESOURCE_CAPACITY: self.feature_dynamic_avg_resource_capacity,
            FeatureEnum.DYNAMIC_MAX_RESOURCE_CAPACITY: self.feature_dynamic_max_resource_capacity,
            FeatureEnum.DYNAMIC_MIN_RESOURCE_CAPACITY: self.feature_dynamic_min_resource_capacity,
            FeatureEnum.DYNAMIC_MIN_RESOURCE_REMAINING: self.feature_min_resource_remaining_vector,
            FeatureEnum.DYNAMIC_MAX_RESOURCE_REMAINING: self.feature_max_resource_remaining_vector,
            FeatureEnum.DYNAMIC_AVG_RESOURCE_REMAINING: self.feature_avg_resource_remaining_vector,
            # Vector GP
            FeatureEnum.DYNAMIC_RESOURCE_CAPACITY_VECTOR: self.feature_dynamic_resource_capacity_vector,
            FeatureEnum.RESOURCE_REQUIREMENT_VECTOR: self.feature_resource_requirement_vector,
            FeatureEnum.RESOURCE_REQUIRED_VECTOR: self.feature_resource_required_vector,
            FeatureEnum.RESOURCE_REMAINING_VECTOR: self.feature_resource_remaining_vector,
            # Project Status
            FeatureEnum.STATUS_AVG_RESOURCE_AVAILABILITY_RATIO: self.status_avg_resource_availability_ratio,
            FeatureEnum.STATUS_MIN_RESOURCE_AVAILABILITY_RATIO: self.status_min_resource_availability_ratio,
            FeatureEnum.STATUS_MAX_RESOURCE_AVAILABILITY_RATIO: self.status_max_resource_availability_ratio,
            # GROUPGP features
            FeatureEnum.GROUP_EARLIEST_START_DATE: self.feature_group_early_start,
            FeatureEnum.GROUP_EARLIEST_FINISH_DATE: self.feature_group_early_finish,
            FeatureEnum.GROUP_LATEST_START_DATE: self.feature_group_late_start,
            FeatureEnum.GROUP_LATEST_FINISH_DATE: self.feature_group_late_finish,
            FeatureEnum.GROUP_SLACK: self.feature_group_slack,
            FeatureEnum.GROUP_DURATION: self.feature_group_duration,
            FeatureEnum.GROUP_OPTIMISTIC_TASK_DURATION: self.feature_group_opt_duration,
            FeatureEnum.GROUP_PESSIMISTIC_TASK_DURATION: self.feature_group_pes_duration,
            FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT: self.feature_group_greatest_rank_positional_weight,
            FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT_ALL: self.feature_group_greatest_rank_positional_weight_all,
            FeatureEnum.GROUP_TOTAL_PREDECESSOR_COUNT: self.feature_group_total_predecessor_count,
            FeatureEnum.GROUP_IMMEDIATE_PREDECESSOR_COUNT: self.feature_group_immediate_predecessor_count,
            FeatureEnum.GROUP_TOTAL_SUCCESSOR_COUNT: self.feature_group_total_successor_count,
            FeatureEnum.GROUP_IMMEDIATE_SUCCESSOR_COUNT: self.feature_group_immediate_successor_count,
            FeatureEnum.GROUP_RESOURCE_REQUIRED: self.feature_group_resource_required,
            FeatureEnum.GROUP_GREATEST_RESOURCE_DEMAND: self.feature_group_greatest_resource_demand,
            FeatureEnum.GROUP_AVG_RESOURCE_REQUIREMENT: self.feature_group_avg_resource_requirement,
            FeatureEnum.GROUP_MIN_RESOURCE_REQUIREMENT: self.feature_group_min_resource_requirement,
            FeatureEnum.GROUP_MAX_RESOURCE_REQUIREMENT: self.feature_group_max_resource_requirement,
            FeatureEnum.GROUP_AVG_RESOURCE_REMAINING: self.feature_group_avg_resource_remaining,
            FeatureEnum.GROUP_MIN_RESOURCE_REMAINING: self.feature_group_min_resource_remaining,
            FeatureEnum.GROUP_MAX_RESOURCE_REMAINING: self.feature_group_max_resource_remaining,
            # Constant feature
            FeatureEnum.CONSTANT_ONE: self.feature_constant_one,
        }

    def feature_early_start(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes["cpm"][self.cur_act]._ESD

    def feature_early_finish(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes["cpm"][self.cur_act]._EFD

    def feature_late_start(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes["cpm"][self.cur_act]._LSD

    def feature_late_finish(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes["cpm"][self.cur_act]._LFD

    def feature_dynamic_earliest_start(self) -> Union[int, float]:
        return self.dynamic_cpm[self.cur_act]._ESD - self.current_time

    def feature_dynamic_earliest_finish(self) -> Union[int, float]:
        return self.dynamic_cpm[self.cur_act]._EFD - self.current_time

    def feature_dynamic_late_start(self) -> Union[int, float]:
        # print(f"{self.dynamic_cpm[self.cur_act]._LSD}|{self.feature_late_start()}")
        return self.dynamic_cpm[self.cur_act]._LSD - self.current_time

    def feature_dynamic_late_finish(self) -> Union[int, float]:
        # print(f"{self.dynamic_cpm[self.cur_act]._LFD}|{self.feature_late_start()}")
        return self.dynamic_cpm[self.cur_act]._LFD - self.current_time

    def feature_dynamic_slack(self) -> Union[int, float]:
        value = (
            self.dynamic_cpm[self.cur_act]._LFD
            - self.rcpsp_problem.mode_details[self.cur_act][self.cur_mode]["duration"]
            - self.current_time
        )
        if value < 0:
            return 0
        return value

    def feature_duration(self) -> Union[int, float]:
        return self.rcpsp_problem.mode_details[self.cur_act][self.cur_mode]["duration"]

    def feature_average_duration(self) -> Union[int, float]:
        return sum(
            [
                self.rcpsp_problem.mode_details[self.cur_act][m]["duration"]
                for m in self.rcpsp_problem.mode_details[self.cur_act]
            ]
        ) / len(self.rcpsp_problem.mode_details[self.cur_act])

    def feature_max_duration(self) -> Union[int, float]:
        return max(
            [
                self.rcpsp_problem.mode_details[self.cur_act][m]["duration"]
                for m in self.rcpsp_problem.mode_details[self.cur_act]
            ]
        )

    def feature_min_duration(self) -> Union[int, float]:
        return min(
            [
                self.rcpsp_problem.mode_details[self.cur_act][m]["duration"]
                for m in self.rcpsp_problem.mode_details[self.cur_act]
            ]
        )

    def feature_opt_duration(self) -> Union[int, float]:
        return self.rcpsp_problem.mode_details[self.cur_act][self.cur_mode][
            "optimistic_duration"
        ]

    def feature_pes_duration(self) -> Union[int, float]:
        return self.rcpsp_problem.mode_details[self.cur_act][self.cur_mode][
            "pessimistic_duration"
        ]

    def feature_max_resource_requirement_across_modes(self) -> Union[int, float]:
        return max(
            [
                self.rcpsp_problem.mode_details[self.cur_act][m][res]
                for m in self.rcpsp_problem.mode_details[self.cur_act]
                for res in self.rcpsp_problem.resources
            ]
        )

    def feature_min_resource_requirement_across_modes(self) -> Union[int, float]:
        return min(
            [
                self.rcpsp_problem.mode_details[self.cur_act][m][res]
                for m in self.rcpsp_problem.mode_details[self.cur_act]
                for res in self.rcpsp_problem.resources
            ]
        )

    def feature_avg_resource_requirement_across_modes(self) -> Union[int, float]:
        return sum(
            [
                self.rcpsp_problem.mode_details[self.cur_act][m][res]
                for m in self.rcpsp_problem.mode_details[self.cur_act]
                for res in self.rcpsp_problem.resources
            ]
        ) / (len(self.rcpsp_problem.resources) * self.rcpsp_problem.max_number_of_mode)

    def feature_greatest_rank_positional_weight(self):
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT
        ][self.cur_act][self.cur_mode]

    def feature_greatest_rank_positional_weight_all(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.GREATEST_RANK_POSITIONAL_WEIGHT_ALL
        ][self.cur_act][self.cur_mode]

    def feature_total_predecessor_count(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.TOTAL_PREDECESSOR_COUNT
        ][self.cur_act]

    def feature_immediate_predecessor_count(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.IMMEDIATE_PREDECESSOR_COUNT
        ][self.cur_act]

    def feature_total_successor_count(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[FeatureEnum.TOTAL_SUCCESSOR_COUNT][
            self.cur_act
        ]

    def feature_immediate_successor_count(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.IMMEDIATE_SUCCESSOR_COUNT
        ][self.cur_act]

    def feature_resources_required(self) -> Union[int, float]:
        if self.cur_mode is None:
            raise ValueError("Mode is not specified.")
        return self.rcpsp_problem.static_attributes[FeatureEnum.RESOURCE_REQUIRED][
            self.cur_act
        ][self.cur_mode]

    def feature_greatest_resource_demand(self) -> Union[int, float]:
        if self.cur_mode is None:
            raise ValueError("Mode is not specified.")
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.GREATEST_RESOURCE_DEMAND
        ][self.cur_act][self.cur_mode]

    def feature_avg_resource_requirement(self) -> Union[int, float]:
        if self.cur_mode is None:
            raise ValueError("Mode is not specified.")
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.AVG_RESOURCE_REQUIREMENT
        ][self.cur_act][self.cur_mode]

    def feature_max_resource_requirement(self) -> Union[int, float]:
        if self.cur_mode is None:
            raise ValueError("Mode is not specified.")
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.MAX_RESOURCE_REQUIREMENT
        ][self.cur_act][self.cur_mode]

    def feature_min_resource_requirement(self) -> Union[int, float]:
        if self.cur_mode is None:
            raise ValueError("Mode is not specified.")
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.MIN_RESOURCE_REQUIREMENT
        ][self.cur_act][self.cur_mode]

    def feature_min_resource_capacity(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[FeatureEnum.MIN_RESOURCE_CAPACITY]

    def feature_max_resource_capacity(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[FeatureEnum.MAX_RESOURCE_CAPACITY]

    def feature_avg_resource_capacity(self) -> Union[int, float]:
        return self.rcpsp_problem.static_attributes[FeatureEnum.AVG_RESOURCE_CAPACITY]

    def feature_dynamic_min_resource_capacity(self) -> Union[int, float]:
        return self.resource_avail_in_time[:, self.current_time].min()

    def feature_dynamic_max_resource_capacity(self) -> Union[int, float]:
        return self.resource_avail_in_time[:, self.current_time].max()

    def feature_dynamic_avg_resource_capacity(self) -> Union[int, float]:
        return self.resource_avail_in_time[:, self.current_time].mean()

    def feature_dynamic_resource_capacity_vector(self) -> np.ndarray:
        return self.resource_avail_in_time[:, self.current_time]

    def feature_resource_requirement_vector(self) -> np.ndarray:
        return self.rcpsp_problem.mode_resources_matrix[self.cur_act][self.cur_mode]

    def feature_resource_required_vector(self) -> np.ndarray:
        return self.rcpsp_problem.static_attributes[
            FeatureEnum.RESOURCE_REQUIRED_VECTOR
        ][self.cur_act][self.cur_mode]

    def feature_resource_remaining_vector(self) -> np.ndarray:
        return (
            self.resource_avail_in_time[:, self.current_time]
            - self.feature_resource_requirement_vector()
        )

    def feature_min_resource_remaining_vector(self) -> np.ndarray:
        return (
            self.resource_avail_in_time[:, self.current_time]
            - self.feature_resource_requirement_vector()
        ).min()

    def feature_max_resource_remaining_vector(self) -> np.ndarray:
        return (
            self.resource_avail_in_time[:, self.current_time]
            - self.feature_resource_requirement_vector()
        ).max()

    def feature_avg_resource_remaining_vector(self) -> np.ndarray:
        return (
            self.resource_avail_in_time[:, self.current_time]
            - self.feature_resource_requirement_vector()
        ).mean()

    def feature_current_time(self) -> Union[int, float]:
        return self.current_time

    def feature_time_to_wait(self) -> Union[int, float]:
        return (
            self.minimum_start_time[(self.cur_act, self.cur_mode)] - self.current_time
        )

    def heuristic_earliest_feasible_finish_time(self) -> Union[int, float]:
        """
        Lova, Antonio; Tormos, Pilar; Barber, Federico (2006): Multi-mode resource constrained project scheduling: scheduling schemes, priority rules and mode selection rules. In Inteligencia Artificial. Revista Iberoamericana de Inteligencia Artificial 10 (30).
        Mode selection rule.
        This mode selection rule selects for each activity the execution mode such that it is scheduled with the feasible finish time as early as possible.
        Therefore, in the S-SGS the following activities to be processed could be executed earlier.
        If ties occur (an activity has several feasible modes with the same minimum value of feasible finish time) the mode with the highest duration is selected.
        """

        for element in self.decision_set:
            if element[0] == self.cur_act:
                if element[1] == self.cur_mode:
                    return (
                        element[2]
                        + self.rcpsp_problem.mode_details[self.cur_act][self.cur_mode][
                            "duration"
                        ]
                    )

    def feature_finish_time_from_now(self) -> Union[int, float]:
        """
        Time-invarant version of heuristic_earliest_feasible_finish_time
        """
        for element in self.decision_set:
            if element[0] == self.cur_act:
                if element[1] == self.cur_mode:
                    return (
                        element[2]
                        + self.rcpsp_problem.mode_details[self.cur_act][self.cur_mode][
                            "duration"
                        ]
                        - self.current_time
                    )

    def heuristic_latest_start_and_finish_time(self) -> Union[int, float]:
        """
        The best priority rule in paper
        Lova, Antonio; Tormos, Pilar; Barber, Federico (2006): Multi-mode resource constrained project scheduling: scheduling schemes, priority rules and mode selection rules. In Inteligencia Artificial. Revista Iberoamericana de Inteligencia Artificial 10 (30).
        Mode selection rule.
        """
        return self.dynamic_cpm[self.cur_act]._LSD + self.dynamic_cpm[self.cur_act]._LFD

    def status_avg_resource_availability_ratio(self) -> simulator_status:
        max_ = max(entry[3] for entry in self.decision_set)
        return (
            (
                self.resource_avail_in_time[:, self.current_time : max_]
                / np.array(list(self.rcpsp_problem.resources.values())).reshape(-1, 1)
            ).sum()
            / (max_ - self.current_time)
            / len(self.rcpsp_problem.resources)
        )

    def status_min_resource_availability_ratio(self) -> simulator_status:
        max_ = max(entry[3] for entry in self.decision_set)
        return (
            (
                self.resource_avail_in_time[:, self.current_time : max_]
                / np.array(list(self.rcpsp_problem.resources.values())).reshape(-1, 1)
            ).sum(axis=-1)
            / 27
        ).min()

    def status_max_resource_availability_ratio(self) -> simulator_status:
        max_ = max(entry[3] for entry in self.decision_set)
        return (
            (
                self.resource_avail_in_time[:, self.current_time : max_]
                / np.array(list(self.rcpsp_problem.resources.values())).reshape(-1, 1)
            ).sum(axis=-1)
            / 27
        ).max()

    ######Grouped features######
    def feature_group_early_start(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_EARLIEST_START_DATE.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_EARLIEST_START_DATE.value] = np.mean(
                    [
                        self.dynamic_cpm[comb[0]]._ESD - self.current_time
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_EARLIEST_START_DATE.value]
        else:
            return np.mean(
            [
                self.dynamic_cpm[comb[0]]._ESD - self.current_time
                for comb in self.cur_combination
            ]
            )

    def feature_group_early_finish(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_EARLIEST_FINISH_DATE.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_EARLIEST_FINISH_DATE.value] = np.mean(
                    [
                        self.dynamic_cpm[comb[0]]._EFD - self.current_time
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_EARLIEST_FINISH_DATE.value]
        else:
            return np.mean(
                [
                    self.dynamic_cpm[comb[0]]._EFD - self.current_time
                    for comb in self.cur_combination
                ]
            )
        

    def feature_group_late_start(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_LATEST_START_DATE.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_LATEST_START_DATE.value] = np.mean(
                    [
                        self.dynamic_cpm[comb[0]]._LSD - self.current_time
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_LATEST_START_DATE.value]
        else:
            return np.mean(
                [
                    self.dynamic_cpm[comb[0]]._LSD - self.current_time
                    for comb in self.cur_combination
                ]
            )

    def feature_group_late_finish(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_LATEST_FINISH_DATE.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_LATEST_FINISH_DATE.value] = np.mean(
                    [
                        self.dynamic_cpm[comb[0]]._LFD - self.current_time
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_LATEST_FINISH_DATE.value]
        else:
            return np.mean(
                [
                    self.dynamic_cpm[comb[0]]._LFD - self.current_time
                    for comb in self.cur_combination
                ]
            )
        

    def feature_group_slack(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_SLACK.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_SLACK.value] = np.mean(
                    [
                        self.dynamic_cpm[comb[0]]._LFD
                        - self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
                        - self.current_time
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_SLACK.value]
        else:
            return np.mean(
                [
                    self.dynamic_cpm[comb[0]]._LFD
                    - self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
                    - self.current_time
                    for comb in self.cur_combination
                ]
            )
    
    def feature_group_duration(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_DURATION.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_DURATION.value] = np.mean(
                    [
                        self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_DURATION.value]
        else:
            return np.mean(
                [
                    self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
                    for comb in self.cur_combination
                ]
            )

    def feature_group_opt_duration(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_OPTIMISTIC_TASK_DURATION.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_OPTIMISTIC_TASK_DURATION.value] = np.mean(
                    [
                        self.rcpsp_problem.mode_details[comb[0]][comb[1]]["optimistic_duration"]
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_OPTIMISTIC_TASK_DURATION.value]
        else:
            return np.mean(
                [
                    self.rcpsp_problem.mode_details[comb[0]][comb[1]]["optimistic_duration"]
                    for comb in self.cur_combination
                ]
            )
        

    def feature_group_pes_duration(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_PESSIMISTIC_TASK_DURATION.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_PESSIMISTIC_TASK_DURATION.value] = np.mean(
                    [
                        self.rcpsp_problem.mode_details[comb[0]][comb[1]]["pessimistic_duration"]
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_PESSIMISTIC_TASK_DURATION.value]
        else:
            return np.mean(
                [
                    self.rcpsp_problem.mode_details[comb[0]][comb[1]][
                        "pessimistic_duration"
                    ]
                for comb in self.cur_combination
            ]
        )

    def feature_group_greatest_rank_positional_weight(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT.value not in self.cached_data:
                combined_list = []
                for comb in self.cur_combination:
                    combined_list.extend(self.rcpsp_problem.successors[comb[0]])
                combined_set = set(combined_list)
                value = np.sum(
                    [
                        self.rcpsp_problem.mode_details[act][1]["duration"]
                        for act in combined_set
                    ]
                )
                for comb in self.cur_combination:
                    value += self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
                self.cached_data[FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT.value] = value

            return self.cached_data[FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT.value]

        else: 
            # get the direct successors of the current combination
            combined_list = []
            for comb in self.cur_combination:
                combined_list.extend(self.rcpsp_problem.successors[comb[0]])
            combined_set = set(combined_list)
            value = np.sum(
                [
                    self.rcpsp_problem.mode_details[act][1]["duration"]
                    for act in combined_set
                ]
            )
            for comb in self.cur_combination:
                value += self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
            return value

    def feature_group_greatest_rank_positional_weight_all(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT_ALL.value not in self.cached_data:
                combined_list = []
                for comb in self.cur_combination:
                    combined_list.extend(self.rcpsp_problem.graph.full_successors[comb[0]])
                combined_set = set(combined_list)
                value = np.sum(
                    [
                        self.rcpsp_problem.mode_details[act][1]["duration"]
                        for act in combined_set
                    ]
                )
                for comb in self.cur_combination:
                    value += self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
                self.cached_data[FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT_ALL.value] = value
            return self.cached_data[FeatureEnum.GROUP_GREATEST_RANK_POSITIONAL_WEIGHT_ALL.value]
        else:
            # get the direct successors of the current combination
            combined_list = []
            for comb in self.cur_combination:
                combined_list.extend(self.rcpsp_problem.graph.full_successors[comb[0]])
            combined_set = set(combined_list)
            value = np.sum(
                [
                    self.rcpsp_problem.mode_details[act][1]["duration"]
                    for act in combined_set
                ]
            )
            for comb in self.cur_combination:
                value += self.rcpsp_problem.mode_details[comb[0]][comb[1]]["duration"]
            return value


    def feature_group_total_predecessor_count(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_TOTAL_PREDECESSOR_COUNT.value not in self.cached_data:
                combined_list = []
                for comb in self.cur_combination:
                    combined_list.extend(self.rcpsp_problem.graph.full_predecessors[comb[0]])
                self.cached_data[FeatureEnum.GROUP_TOTAL_PREDECESSOR_COUNT.value] = len(set(combined_list))
            return self.cached_data[FeatureEnum.GROUP_TOTAL_PREDECESSOR_COUNT.value]
        else:
            combined_list = []
            for comb in self.cur_combination:
                combined_list.extend(self.rcpsp_problem.graph.full_predecessors[comb[0]])
            return len(set(combined_list))

    def feature_group_immediate_predecessor_count(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_IMMEDIATE_PREDECESSOR_COUNT.value not in self.cached_data:
                combined_list = []
                for comb in self.cur_combination:
                    combined_list.extend(self.rcpsp_problem.graph.full_predecessors[comb[0]])
                self.cached_data[FeatureEnum.GROUP_IMMEDIATE_PREDECESSOR_COUNT.value] = len(set(combined_list))
            return self.cached_data[FeatureEnum.GROUP_IMMEDIATE_PREDECESSOR_COUNT.value]
        else:
            combined_list = []
            for comb in self.cur_combination:
                combined_list.extend(self.rcpsp_problem.predecessors[comb[0]])
            return len(set(combined_list))

    def feature_group_total_successor_count(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_TOTAL_SUCCESSOR_COUNT.value not in self.cached_data:
                combined_list = []
                for comb in self.cur_combination:
                    combined_list.extend(self.rcpsp_problem.graph.full_successors[comb[0]])
                self.cached_data[FeatureEnum.GROUP_TOTAL_SUCCESSOR_COUNT.value] = len(set(combined_list))
            return self.cached_data[FeatureEnum.GROUP_TOTAL_SUCCESSOR_COUNT.value]
        else:
            combined_list = []
            for comb in self.cur_combination:
                combined_list.extend(self.rcpsp_problem.graph.full_successors[comb[0]])
            return len(set(combined_list))

    def feature_group_immediate_successor_count(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_IMMEDIATE_SUCCESSOR_COUNT.value not in self.cached_data:
                combined_list = []
                for comb in self.cur_combination:
                    combined_list.extend(self.rcpsp_problem.successors[comb[0]])
                self.cached_data[FeatureEnum.GROUP_IMMEDIATE_SUCCESSOR_COUNT.value] = len(set(combined_list))
            return self.cached_data[FeatureEnum.GROUP_IMMEDIATE_SUCCESSOR_COUNT.value]
        else:
            combined_list = []
            for comb in self.cur_combination:
                combined_list.extend(self.rcpsp_problem.successors[comb[0]])
            return len(set(combined_list))

    def feature_group_resource_required(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_RESOURCE_REQUIRED.value not in self.cached_data:
                resource_requirement = np.sum(
                    [
                        self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ],
                    axis=0,
                )
                self.cached_data[FeatureEnum.GROUP_RESOURCE_REQUIRED.value] = np.sum(
                    [1 if res > 0 else 0 for res in resource_requirement]
                )
            return self.cached_data[FeatureEnum.GROUP_RESOURCE_REQUIRED.value]
        else:
            resource_requirement = np.sum(
                [
                    self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                    for comb in self.cur_combination
                ],
                axis=0,
            )
            return np.sum([1 if res > 0 else 0 for res in resource_requirement])

    def feature_group_greatest_resource_demand(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_GREATEST_RESOURCE_DEMAND.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_GREATEST_RESOURCE_DEMAND.value] = np.sum(
                    [
                        self.rcpsp_problem.static_attributes[
                            FeatureEnum.GREATEST_RESOURCE_DEMAND
                        ][comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ]
                )
            return self.cached_data[FeatureEnum.GROUP_GREATEST_RESOURCE_DEMAND.value]
        else:
            return np.sum(
                [
                    self.rcpsp_problem.static_attributes[
                        FeatureEnum.GREATEST_RESOURCE_DEMAND
                    ][comb[0]][comb[1]]
                    for comb in self.cur_combination
                ]
            )

    def feature_group_avg_resource_requirement(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_AVG_RESOURCE_REQUIREMENT.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_AVG_RESOURCE_REQUIREMENT.value] = np.mean(
                    np.sum(
                        [
                            self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                            for comb in self.cur_combination
                        ],
                        axis=0,
                    )
                )
            return self.cached_data[FeatureEnum.GROUP_AVG_RESOURCE_REQUIREMENT.value]
        else: 
            return np.mean(
                np.sum(
                    [
                        self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ],
                    axis=0,
                )
            )

    def feature_group_max_resource_requirement(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_MAX_RESOURCE_REQUIREMENT.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_MAX_RESOURCE_REQUIREMENT.value] = np.max(
                    np.sum(
                        [
                            self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                            for comb in self.cur_combination
                        ],
                        axis=0,
                    )
                )
            return self.cached_data[FeatureEnum.GROUP_MAX_RESOURCE_REQUIREMENT.value]
        else:
            return np.max(
                np.sum(
                    [
                        self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ],
                    axis=0,
                )
            )

    def feature_group_min_resource_requirement(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_MIN_RESOURCE_REQUIREMENT.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_MIN_RESOURCE_REQUIREMENT.value] = np.min(
                    np.sum(
                        [
                            self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                            for comb in self.cur_combination
                        ],
                        axis=0,
                    )
                )
            return self.cached_data[FeatureEnum.GROUP_MIN_RESOURCE_REQUIREMENT.value]
        else: 
            return np.min(
                np.sum(
                    [
                        self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ],
                    axis=0,
                )
            )

    def feature_group_min_resource_remaining(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_MIN_RESOURCE_REMAINING.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_MIN_RESOURCE_REMAINING.value] = np.min(
                    self.resource_avail_in_time[:, self.current_time]
                    - np.sum(
                        [
                            self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                            for comb in self.cur_combination
                        ],
                        axis=0,
                    )
                )
            return self.cached_data[FeatureEnum.GROUP_MIN_RESOURCE_REMAINING.value]
        else:
           return np.min(
                self.resource_avail_in_time[:, self.current_time]
                - np.sum(
                    [
                        self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ],
                    axis=0,
                )
            )

    def feature_group_max_resource_remaining(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_MAX_RESOURCE_REMAINING.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_MAX_RESOURCE_REMAINING.value] = np.max(
                    self.resource_avail_in_time[:, self.current_time]
                    - np.sum(
                        [
                            self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                            for comb in self.cur_combination
                        ],
                        axis=0,
                    )
                )
            return self.cached_data[FeatureEnum.GROUP_MAX_RESOURCE_REMAINING.value]
        else:
            return np.max(
                self.resource_avail_in_time[:, self.current_time]
                - np.sum(
                    [
                        self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ],
                    axis=0,
                )
            )

    def feature_group_avg_resource_remaining(self) -> Union[int, float]:
        if self.cache_enabled:
            if FeatureEnum.GROUP_AVG_RESOURCE_REMAINING.value not in self.cached_data:
                self.cached_data[FeatureEnum.GROUP_AVG_RESOURCE_REMAINING.value] = np.mean(
                    self.resource_avail_in_time[:, self.current_time]
                    - np.sum(
                        [
                            self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                            for comb in self.cur_combination
                        ],
                        axis=0,
                    )
                )
            return self.cached_data[FeatureEnum.GROUP_AVG_RESOURCE_REMAINING.value]
        else:
            return np.mean(
                self.resource_avail_in_time[:, self.current_time]
                - np.sum(
                    [
                        self.rcpsp_problem.mode_resources_matrix[comb[0]][comb[1]]
                        for comb in self.cur_combination
                    ],
                    axis=0,
                )
            )
    
    def feature_constant_one(self) -> Union[int, float]:
        """A constant feature that always returns 1.0."""
        return 1.0

    @classmethod
    def get_simulator(
        cls,
        simulator_type: Union[str, SimulatorEnum],
        **kwargs,
    ) -> "Simulator":
        """_summary_

        Args:
            type (Union[str, SimulatorEnum]): Simulator的类型，目前支持Group, Two_phase, Immediate_break
            **kargs: 与Simulator相关的参数，因为不同的Simulator可能需要不同的参数
                choose_type: decision-making的策略，用于构建Solution
                eligible_option: Eligible的策略，用于构建Solution

        Returns:
            Simulator: 用于模拟项目执行的Simulator
        """
        if isinstance(simulator_type, str):
            simulator_type = SimulatorEnum(simulator_type)
        match simulator_type:
            case SimulatorEnum.Immediate_break:
                from dynamicRCPSP.simulator.dynamic_simulator import DynamicSimulator

                return DynamicSimulator(eligible_option=kwargs["eligible_option"])
            case SimulatorEnum.Two_phase:
                from dynamicRCPSP.simulator.dynamic_simulator_virtual import (
                    dynamicSimulatorVirtual,
                )

                return dynamicSimulatorVirtual(
                    eligible_option=kwargs["eligible_option"]
                )
            case SimulatorEnum.Group:
                from dynamicRCPSP.simulator.dynamic_simulator_group import (
                    GroupSelectionDynamicSimulator,ActivityOrderingMethod,GroupSelectionMethod
                )

                return GroupSelectionDynamicSimulator(
                    eligible_option=kwargs.get("eligible_option", "ndelay"),
                    activity_ordering_method=kwargs.get("activity_ordering_method", "knee"),
                    group_selection_method=kwargs.get("group_selection_method", "tree_enumeration"),
                    group_remove_subsets=kwargs.get("group_remove_subsets", True),
                )
            case _:
                raise ValueError(f"Simulator type {simulator_type} is not supported")

    ########################################
    # Abstract methods
    ########################################

    @abstractmethod
    def buildSolution(self, domain: ANY_RCPSP, choose: callable) -> RCPSPSolution:
        pass

    @abstractmethod
    def _compute_dynamic_cpm():
        pass
