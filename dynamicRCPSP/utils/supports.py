from typing import Iterable
from deap import tools


class RefreshHallOfFame(tools.HallOfFame):
    """原生DEAP的HallOfFame类的修改版
    由于seed rotation的存在，每代个体评估师使用的案例均有所差别，不同代之间的最好个体不具有可比性
    因此每次更新都会清除当前HallOfFame中的fitnesses
    """

    def update(self, population):
        super().clear()  # del all fitnesses in the HOF
        super().update(population)


class PopulationArchive(list):
    """A class used to store population of each generation

    Args:
        list (_type_): _description_
    """

    def fitness_to_csv(self, filepath: str):
        """Export this archive to a csv file

        Args:
            filepath (str): _description_
        """
        import csv  # Export archive to csv

        with open(filepath, "w", newline="") as csv_file:
            fieldsnames: list = ["gen", "fitness", "validation_fitness"]
            writer = csv.DictWriter(csv_file, fieldnames=fieldsnames)
            writer.writeheader()
            for gen, cur_pop in enumerate(self):
                for ind in cur_pop:
                    writer.writerow({"gen": gen, "fitness": ind.fitness.values[0]})


from optparse import HelpFormatter, Option, OptionParser as BaseOptionParser


class OptionParse(BaseOptionParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_option(
            "-m",
            "--gp_mode",
            action="store",
            dest="gp_mode",
            default="fast",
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
            "--logfilepath",
            action="store",
            dest="logfilepath",
            default="./result.json",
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
