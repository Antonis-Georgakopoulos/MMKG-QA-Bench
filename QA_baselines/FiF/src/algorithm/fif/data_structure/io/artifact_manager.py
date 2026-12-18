
import os
from typing import Optional, Dict, Any, List, Tuple


from src.dataset.base_dataset import BaseDataset
import src.utils.directory as DirUtils
import src.utils.file_io as IOUtils





class ArtifactManager:
    
    def __init__(self,
        algorithm_name: str,
        dataset: BaseDataset,
    ):
        _mnt_artifacts_dir = DirUtils.mnt_artifacts_dir()
        
        self._cur_setting_artifacts_dir = os.path.join(
            _mnt_artifacts_dir,
            algorithm_name,
            dataset.name
        )
        
        _algorithm_config_dir = DirUtils.algorithm_config_dir()
        artifacts_dir_cfg = IOUtils.read_yaml(os.path.join(_algorithm_config_dir, algorithm_name, "artifacts.yaml"))

        # Helper function to create artifact paths
        def _make_path(key: str) -> str:
            return os.path.join(self._cur_setting_artifacts_dir, artifacts_dir_cfg[key])
        
        # Initialize all artifact paths
        self._image_components_path     = os.path.join(DirUtils.mnt_dataset_dir(), dataset.name, "image_components/dev")
        self._multimodal_docs_path      = _make_path("multimodal_documents")
        self._cache_path                = _make_path("cache")
        self._subimage_components_path  = _make_path("subimage_components")
        self._image_summaries_path      = _make_path("image_summaries")
        self._serializations_path       = _make_path("serializations")
        self._query_decompositions_path = _make_path("query_decomposition")
        self._embeddings_path           = _make_path("embeddings")

        return
    
    
    @property
    def image_components_path(self) -> str:
        return self._image_components_path
    
    @property
    def multimodal_documents_path(self) -> str:
        return self._multimodal_docs_path
    
    @property
    def cache_path(self) -> str:
        return self._cache_path
    
    @property
    def subimage_components_path(self) -> str:
        return self._subimage_components_path
    
    @property
    def image_summaries_path(self) -> str:
        return self._image_summaries_path

    @property
    def serializations_path(self) -> str:
        return self._serializations_path

    @property
    def query_decompositions_path(self) -> str:
        return self._query_decompositions_path

    @property
    def embeddings_path(self) -> str:
        return self._embeddings_path

