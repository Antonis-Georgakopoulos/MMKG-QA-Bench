import os
import json
import yaml
from typing import Any, Dict


from src.utils.file_io import read_yaml
from env import WORK_DIRECTORY, CONFIG_DIR, MNT_DIRECTORY

DIRECTORY_YAML = "directory.yaml"






def config_dir() -> str:
    """
    Get the configuration directory path.
    """
    return os.path.join(WORK_DIRECTORY, CONFIG_DIR)

def get_directory_cfg() -> Dict[str, Any]:
    """
    Get the directory configuration from the YAML file.
    """
    directory_cfg = read_yaml(os.path.join(config_dir(), DIRECTORY_YAML))
    return directory_cfg



# WORK

def logs_dir() -> str:
    """
    Get the logs directory path from the configuration file.
    `logs_subdir`
    """
    directory_cfg = get_directory_cfg()
    
    logs_dir = directory_cfg["logs_dir"]
    logs_directory = os.path.join(WORK_DIRECTORY, logs_dir)
    
    return logs_directory

# WORK CONFIGS

def dataset_config_dir() -> str:
    """
    Get the dataset configuration directory path.
    """
    _config_dir = config_dir()
    directory_cfg = get_directory_cfg()
    
    dataset_config_subdir = directory_cfg["dataset_config_subdir"]
    dataset_config_dir = os.path.join(_config_dir, dataset_config_subdir)
    
    return dataset_config_dir


def algorithm_config_dir() -> str:
    """
    Get the algorithm configuration directory path.
    """
    _config_dir = config_dir()
    directory_cfg = get_directory_cfg()
    
    algorithm_config_subdir = directory_cfg["algorithm_config_subdir"]
    algorithm_config_dir = os.path.join(_config_dir, algorithm_config_subdir)
    
    return algorithm_config_dir

def experiment_config_dir() -> str:
    """
    Get the experiment configuration directory path.
    """
    _config_dir = config_dir()
    directory_cfg = get_directory_cfg()
    
    experiment_config_subdir = directory_cfg["experiment_config_subdir"]
    experiment_config_dir = os.path.join(_config_dir, experiment_config_subdir)
    
    return experiment_config_dir

def mllm_config_dir() -> str:
    """
    Get the MLLM configuration directory path.
    """
    _config_dir = config_dir()
    directory_cfg = get_directory_cfg()
    
    model_config_subdir = directory_cfg["model_config_subdir"]
    mllm_config_subdir = directory_cfg["mllm_config_subdir"]
    mllm_config_dir = os.path.join(_config_dir, model_config_subdir, mllm_config_subdir)
    
    return mllm_config_dir

def embedder_config_dir() -> str:
    """
    Get the embedder configuration directory path.
    """
    _config_dir = config_dir()
    directory_cfg = get_directory_cfg()
    
    model_config_subdir = directory_cfg["model_config_subdir"]
    embedder_config_subdir = directory_cfg["embedder_config_subdir"]
    embedder_config_dir = os.path.join(_config_dir, model_config_subdir, embedder_config_subdir)
    
    return embedder_config_dir







# MNT

def mnt_dataset_dir() -> str:
    """
    Get the dataset directory path from the configuration file.
    `dataset_subdir`
    """
    directory_cfg = get_directory_cfg()
    
    dataset_mnt_subdir = directory_cfg["dataset_subdir"]
    dataset_directory = os.path.join(MNT_DIRECTORY, dataset_mnt_subdir)
    
    return dataset_directory

def mnt_artifacts_dir() -> str:
    """
    Get the artifacts directory path from the configuration file.
    `artifacts_subdir`
    """
    directory_cfg = get_directory_cfg()
    
    artifacts_mnt_subdir = directory_cfg["artifacts_subdir"]
    artifacts_directory = os.path.join(MNT_DIRECTORY, artifacts_mnt_subdir)
    
    return artifacts_directory

def mnt_algorithm_results_dir() -> str:
    """
    Get the algorithm results directory path from the configuration file.
    `algorithm_results_subdir`
    """
    directory_cfg = get_directory_cfg()
    
    algorithm_results_mnt_subdir = directory_cfg["algorithm_results_subdir"]
    algorithm_results_directory = os.path.join(MNT_DIRECTORY, algorithm_results_mnt_subdir)
    
    return algorithm_results_directory