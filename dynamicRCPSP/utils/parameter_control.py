import collections
import param


class GPParameters(param.Parameterized):
    representation = param.Selector(
        objects=["vector", "scalar","condition", "group"], doc="Representation type"
    )
    mutation_rate = param.Number(0.1, bounds=(0, 1), doc="Mutation rate")
    crossover_rate = param.Number(0.9, bounds=(0, 1), doc="Crossover rate")
    n_generations = param.Integer(5, bounds=(1, None), doc="Number of generations")
    population_size = param.Integer(10, bounds=(1, None), doc="Population size")
    elitism = param.Integer(1, bounds=(0, None), doc="Elitism")
    tournament_size = param.Integer(2, bounds=(1, None), doc="Tournament size")
    max_program_depth = param.Integer(8, bounds=(1, None), doc="Max program depth")
    init_max_tree_depth = param.Integer(6, bounds=(1, None), doc="Init max tree depth")
    init_min_tree_depth = param.Integer(2, bounds=(1, None), doc="Init min tree depth")
    mut_min_tree_depth = param.Integer(4, bounds=(1, None), doc="Mut min tree depth")
    mut_max_tree_depth = param.Integer(4, bounds=(1, None), doc="Mut max tree depth")
    constant_factor = param.Number(
        1, bounds=(0, 1), doc="Constant factor (only for factor representation)"
    )
    tree_mutation_only = param.Boolean(
        True, doc="Only mutate tree (only for factor representation)"
    )

    def full(self):
        self.mutation_rate = 0.15
        self.crossover_rate = 0.8
        self.n_generations = 199
        self.population_size = 1000
        self.elitism = 10
        self.tournament_size = 7
        self.max_program_depth = 8
        self.init_max_tree_depth = 6
        self.init_min_tree_depth = 2
        self.mut_min_tree_depth = 4
        self.mut_max_tree_depth = 4

    def fast(self):
        self.mutation_rate = 0.15
        self.crossover_rate = 0.8
        self.n_generations = 20
        self.population_size = 1000
        self.elitism = 10
        self.tournament_size = 7
        self.max_program_depth = 8
        self.init_max_tree_depth = 6
        self.init_min_tree_depth = 2
        self.mut_min_tree_depth = 4
        self.mut_max_tree_depth = 4

    def debug(self):
        self.mutation_rate = 0.15
        self.crossover_rate = 0.8
        self.n_generations = 5
        self.population_size = 15
        self.elitism = 1
        self.tournament_size = 3
        self.max_program_depth = 8
        self.init_max_tree_depth = 6
        self.init_min_tree_depth = 2
        self.mut_min_tree_depth = 4
        self.mut_max_tree_depth = 4

    def __init__(self, **params):
        super().__init__()
        if params.get("mode") == "debug":
            self.debug()
        elif params.get("mode") == "full":
            self.full()
        elif params.get("mode") == "fast":
            self.fast()
        else:
            raise ValueError("Invalid mode")


class ScenarioParameters(param.Parameterized):
    type = param.String("HH", doc="Scenario name")
    RR = param.Number(
        1,
        bounds=(0, 1),
        doc="The ratio of Resource types required by the activity to the total resource type",
    )


class SimulatorParameters(param.Parameterized):
    from dynamicRCPSP.simulator.base_simulator import SimulatorEnum, EligbleOptionEnum

    type = param.ClassSelector(
        class_=SimulatorEnum, default=SimulatorEnum.Immediate_break
    )
    eligible_option = param.ClassSelector(
        class_=EligbleOptionEnum, default=EligbleOptionEnum.Ndelay
    )


class GeneralParameters(param.Parameterized):
    multiprocess = param.Integer(1, bounds=(1, None), doc="Number of CPUs")
    seed = param.Integer(0, bounds=(0, None), doc="Random seed")
    logdir = param.String("result/", doc="Log file name")
    index_of_run = param.Integer(0, bounds=(0, None), doc="Index of run")


class ParameterBase(param.Parameterized):
    def __init__(self, **params):
        super().__init__()
        gp_mode = params.get("gp_mode", "debug")
        self.gp: GPParameters = GPParameters(mode=gp_mode)
        self.general: GeneralParameters = GeneralParameters()
        self.scenario: ScenarioParameters = ScenarioParameters()
        self.simulator: SimulatorParameters = SimulatorParameters()

    def __str__(self):
        # 寻找该对象下所有Parameterized类型的成员
        from param.parameterized import Parameterized

        params = [
            name
            for name, obj in self.__dict__.items()
            if isinstance(obj, Parameterized)
        ]
        msg = "Parameters:\n"
        msg += "====================\n"
        for param in params:
            msg += "--------------------\n"
            msg += f"{param}:\n"
            for name, value in getattr(self, param).param.get_param_values():
                if name == "name":  # 跳过name属性（该属性是Parameterized的默认属性）
                    continue
                msg += f"{name}: {value}\n"
        msg += "====================\n"
        return msg


from optparse import OptionParser as BaseOptionParser


class OptionParse(BaseOptionParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_option(
            "-m",
            "--gp_mode",
            action="store",
            dest="gp_mode",
            default="debug",
            help="GP mode: fast, standard, debug",
        )
        self.add_option(
            "--seed",
            action="store",
            dest="seed",
            type="int",
            default=0,
            help="Seed number for random number generator",
        )
        self.add_option(
            "--scenario",
            action="store",
            dest="scenario",
            default="HL",
            help="Scenario name",
        )
        self.add_option(
            "--logdir",
            action="store",
            dest="logdir",
            default="results/",
            help="Location to save the result/log file",
        )
        self.add_option(
            "--multiprocess",
            action="store",
            dest="multiprocess",
            type="int",
            default="1",
            help="Number of processes to use",
        )
        self.add_option(
            "--constant_factor",
            action="store",
            dest="constant_factor",
            type="float",
            default=1.0,
            help="The constant factor for the GP",
        )
        self.add_option(
            "--eligble_option",
            action="store",
            dest="eligible_option",
            default="ndelay",
            help="Eligible option: ndelay, expanded, all",
        )
        self.add_option(
            "--simulator_type",
            action="store",
            dest="simulator_type",
            default="immediate_break",
            help="Simulator type: immediate_break, delayed_break",
        )
        self.add_option(
            "--RR",
            action="store",
            dest="simulator_RR",
            type="float",
            default=1,
            help="The ratio of Resource types required by the activity to the total resource type",
        )

        self.add_option(
            "--representation",
            action="store",
            dest="representation",
            type="str",
            default="scalar",
            help="Representation type: scalar, vector, condition, group",
        )
        self.add_option(
            "--index",
            action="store",
            dest="index",
            type="int",
            default=0,
            help="Index of run",
        )
        self.add_option(
            "--data_dir",
            action="store",
            dest="data_dir",
            type="str",
            default=None,
            help="Data directory",
        )


if __name__ == "__main__":
    b = ParameterBase(gp_mode="debug")
    # b.GP.mutation = 0.5

    print(b.GP.mutation)
