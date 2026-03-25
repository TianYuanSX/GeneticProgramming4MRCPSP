# 包含所有的terminals和functions
# 用于单独运行某个rule以及分析结果
from deap import gp
from dynamicRCPSP.simulator.base_simulator import (
    abs_operator,
    add_operator,
    agg_max,
    agg_mean,
    agg_min,
    agg_sum,
    EligbleOptionEnum,
    FeatureEnum,
    max_operator,
    min_operator,
    mul_operator,
    neg_operator,
    protected_div_operator,
    Simulator,
    SimulatorEnum,
    sub_operator,
    if_then_else,
    greater_equal_than,
    less_equal_than,
    return_10_percent,
    return_20_percent,
    return_30_percent,
    return_40_percent,
    return_50_percent,
    return_60_percent,
    return_70_percent,
    return_80_percent,
    return_90_percent,
)

from dynamicRCPSP.gp.representation.factorgp import NonDelayFactorGP

class GPHelper:
    percent_features = [
        return_10_percent,
        return_20_percent,
        return_30_percent,
        return_40_percent,
        return_50_percent,
        return_60_percent,
        return_70_percent,
        return_80_percent,
        return_90_percent,
    ]

    def __init__(self, **args):
        # Initialize the simulator
        # TODO: 自动化配置
        simulator_type = args['gp']['simulator'].get("type", "immediate_break")
        eligible_option = args['gp']['simulator'].get("eligible_option", "ndelay")
        activity_ordering_method = args['gp']['simulator'].get("activity_ordering_method", "knee")
        group_selection_method = args['gp']['simulator'].get("group_selection_method", "tree_enumeration")
        group_remove_subsets = args['gp']['simulator'].get("group_remove_subsets", True)
        self.simulator = Simulator.get_simulator(
            simulator_type,eligible_option=eligible_option,
            activity_ordering_method=activity_ordering_method,
            group_selection_method=group_selection_method,
            group_remove_subsets=group_remove_subsets
        )
        self.pset = gp.PrimitiveSet("MAIN", 0)
        self.representation = NonDelayFactorGP
        # add all terminals and functions
        for feature in FeatureEnum:
            self.pset.addTerminal(
                self.simulator.feature_function_map[feature], 
                name=feature.value
            )
        # Add the percent features
        for percent_feature in self.percent_features:
            self.pset.addTerminal(percent_feature, name=percent_feature.__name__)

        # Add the operators to the primitive set
        self.pset.addPrimitive(add_operator, 2, name="add")
        self.pset.addPrimitive(sub_operator, 2, name="sub")
        self.pset.addPrimitive(mul_operator, 2, name="mul")
        self.pset.addPrimitive(protected_div_operator, 2, name="div")
        self.pset.addPrimitive(neg_operator, 1, name="neg")
        self.pset.addPrimitive(abs_operator, 1, name="abs")
        self.pset.addPrimitive(max_operator, 2, name="max")
        self.pset.addPrimitive(min_operator, 2, name="min")
        self.pset.addPrimitive(agg_max, 1, name="agg_max")
        self.pset.addPrimitive(agg_min, 1, name="agg_min")
        self.pset.addPrimitive(agg_sum, 1, name="agg_sum")
        self.pset.addPrimitive(agg_mean, 1, name="agg_mean")
        self.pset.addPrimitive(if_then_else, 3, name="if_then_else")
        self.pset.addPrimitive(greater_equal_than, 2, name="greater_equal_than")
        self.pset.addPrimitive(less_equal_than, 2, name="less_equal_than")


        self.pset.addPrimitive(add_operator, 2)
        self.pset.addPrimitive(sub_operator, 2)
        self.pset.addPrimitive(mul_operator, 2)
        self.pset.addPrimitive(protected_div_operator, 2)
        self.pset.addPrimitive(neg_operator, 1)
        self.pset.addPrimitive(abs_operator, 1)
        self.pset.addPrimitive(max_operator, 2)
        self.pset.addPrimitive(min_operator, 2)

if __name__ == "__main__":
    GPHelper()