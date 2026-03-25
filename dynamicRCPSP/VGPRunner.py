from omegaconf import DictConfig, OmegaConf
import hydra


@hydra.main(version_base=None, config_path="config", config_name="surrogateGP")
def GPRunner(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    cfg.gp.update(cfg.gp.parameters_group[cfg.gp.mode])
    del cfg.gp["parameters_group"]
    # print all configurations
    print(OmegaConf.to_yaml(cfg,resolve=True))
    match cfg.gp.representation:
        case "vector":
            from dynamicRCPSP.algorithms.vectorGP import VectorGP as GP_algorithm
        case "scalar":
            from dynamicRCPSP.algorithms.scalarGP import ScalarGP as GP_algorithm
        case "condition":
            from dynamicRCPSP.algorithms.conditionGP import ConditionGP as GP_algorithm
        case "group":
            from dynamicRCPSP.algorithms.groupGP import GroupGP as GP_algorithm
        case "ordered_group":
            from dynamicRCPSP.algorithms.group_multiGP import GroupMultiTreeGP as GP_algorithm
        case "coevo":
            from dynamicRCPSP.algorithms.group_coevo import CoEvolutionGP as GP_algorithm
        case "reuseGP":
            from dynamicRCPSP.algorithms.reuseGP import ReuseGP as GP_algorithm
        case "two_stage_FSGP":
            from dynamicRCPSP.algorithms.feature_selection_GP import GroupMultiTreeGP as GP_algorithm
        case "surrogate":
            from dynamicRCPSP.algorithms.surrogate_assist_group_multiGP import SurrogateAssistedMultiTreeGP as GP_algorithm
        case "mapelites":
            from dynamicRCPSP.algorithms.map_eliteGP import MAPElitesGP as GP_algorithm

    # load the scenario
    from dynamicRCPSP.problem.scenario_manager import (
        TrainingBatchProvider,
        TestingBatchProvider,
        StaticBatchProvider
    )
    import os
    # load the training set
    match cfg.problem.training_batch_provider:
        case "seed_rotation":
            training_set_provider = TrainingBatchProvider(
                os.path.join(cfg.problem.data_dir, cfg.problem.res),
                cfg.problem.os,
                "Uniform",
                instance_start_index=1,
                instance_end_index=5,
    )
        case "fixed":
            training_set_provider = StaticBatchProvider(
                os.path.join(cfg.problem.data_dir, cfg.problem.res),
                cfg.problem.os,
                "Uniform",
                instance_start_index=1,
                instance_end_index=5,
            )
    # load the testing set
    test_set_provider = TestingBatchProvider(
        os.path.join(cfg.problem.data_dir, cfg.problem.res),
        cfg.problem.os,
        "Uniform_test",
        instance_start_index=1,
        instance_end_index=5,
        sample_start_index=0,
        sample_end_index=10,
    )
    # load algorithms
    solver = GP_algorithm(cfg)
    # run the algorithms
    import random
    import os

    logfilepath = os.path.join(
        cfg.general.logdir, f"{cfg.general.index_of_run}.json"
    )
    # create log directory if not exists
    os.makedirs(cfg.general.logdir, exist_ok=True)
    random.seed(cfg.general.seed)
    solver.solve(
        training_set_provider,
        test_set_provider,
        output_filepath=logfilepath,
    )


if __name__ == "__main__":
    GPRunner()
