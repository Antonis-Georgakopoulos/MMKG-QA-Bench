"""
Configuration manager for FiF Retriever.
Handles loading, merging, and saving configuration files.
"""

from __future__ import annotations
import os
from typing import Any, Dict, Optional
from argparse import Namespace
import copy

import src.utils.file_io as IOUtils


class RetrieverConfig:
    """
    Manages retriever configuration with support for loading from YAML,
    merging with argparse arguments, and saving to output directory.

    Usage:
        config = RetrieverConfig.from_file(config_path)
        config += args  # Merge argparse arguments
        config.save(output_path)
    """

    def __init__(self, config_dict: Dict[str, Any]) -> None:
        self._config = copy.deepcopy(config_dict)


    @classmethod
    def from_file(cls, config_path: str) -> RetrieverConfig:
        config_dict = IOUtils.read_yaml(config_path)
        return cls(config_dict)


    def save(self, output_path: str) -> None:
        IOUtils.write_yaml(self._config, output_path)


    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)


    def get_nested(self, *keys: str, default: Any = None) -> Any:
        """
        Get a nested configuration value.

        Args:
            *keys: Sequence of keys to navigate (e.g., "sample", "seed")
            default: Default value if path not found

        Returns:
            Configuration value
        """
        current = self._config
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current


    def to_dict(self) -> Dict[str, Any]:
        """
        Get the entire configuration as a dictionary.

        Returns:
            Deep copy of configuration dictionary
        """
        return copy.deepcopy(self._config)

    def __iadd__(self, args: Optional[Namespace]) -> RetrieverConfig:
        """
        Merge argparse arguments into configuration using += operator.
        Only overrides values that are explicitly provided (not None).

        Args:
            args: argparse.Namespace object with command-line arguments

        Returns:
            self (for method chaining)
        """
        if args is None:
            return self

        # Define mapping from argparse attribute to config path
        # Format: (arg_name, config_path, is_nested)
        mappings = [
            # Top-level configs
            ("run_name", ["run_name"]),
            ("mode", ["mode"]),
            ("target_dataset", ["target_dataset"]),
            ("sample_seed", ["sample", "seed"]),
            ("sample_num", ["sample", "num"]),
            ("overwrite", ["overwrite"]),
            ("num_workers", ["num_workers"]),
            ("document_search_mode", ["document_search_mode"]),
            ("component_search_mode", ["component_search_mode"]),

            # Parameters
            ("top_k_edges", ["parameters", "top_k_edges"]),
            ("beam_width", ["parameters", "beam_width"]),
            ("num_iterations", ["parameters", "num_iterations"]),
            ("hop_mode", ["parameters", "hop_mode"]),
            ("verifier_candidates_k", ["parameters", "verifier_candidates_k"]),
            ("verifier_top_k", ["parameters", "verifier_top_k"]),
            ("reasoning_model", ["parameters", "reasoning_model"]),
            ("reasoning_effort", ["parameters", "reasoning_effort"]),
            ("reasoning_gpu_num", ["parameters", "reasoning_gpu_num"]),
            ("component_char_limit", ["parameters", "component_char_limit"]),
            ("embedding_model", ["parameters", "embedding_model"]),
            ("embedding_gpu_num", ["parameters", "embedding_gpu_num"]),
            ("index_gpu_num", ["parameters", "index_gpu_num"]),
        ]

        arg_dict = vars(args)
        for arg_name, config_path in mappings:
            arg_value = arg_dict.get(arg_name)

            # Skip if argument was not provided
            if arg_value is None:
                continue

            # Navigate to the nested config location and update
            current = self._config
            for key in config_path[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            current[config_path[-1]] = arg_value

        return self

    def __getitem__(self, key: str) -> Any:
        """
        Dictionary-style access to top-level config values.

        Args:
            key: Configuration key

        Returns:
            Configuration value
        """
        return self._config[key]


    def __repr__(self) -> str:
        return f"RetrieverConfig({self._config})"
