from typing import Dict, Type

from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component


class ComponentFactory:
    """
    Factory class for creating Component instances based on modality.

    Usage:
        factory = ComponentFactory()
        component = factory.create(modality=Modality.TEXT.value, **kwargs)
    """

    # Class-level registry shared across factory instances
    _registry: Dict[str, Type[Component]] = {}

    def __init__(self) -> None:
        # Instance initializer retained for potential future state
        self._instance_name: str = "ComponentFactory"

    @classmethod
    def register(cls, modality_value: str, implementation: Type[Component]) -> None:
        """
        Register a concrete implementation for a specific modality.

        Args:
            modality_value: The modality value (e.g., "text", "table", "image")
            implementation: The concrete class to instantiate for this modality
        """
        cls._registry[modality_value] = implementation

    def create(self, modality: str, **kwargs) -> Component:
        """
        Create a Component instance based on the specified modality.

        Args:
            modality: The modality value (e.g., "text", "table", "image")
            **kwargs: Additional arguments to pass to the component constructor

        Returns:
            An instance of the appropriate Component implementation

        Raises:
            ValueError: If the modality is not registered
        """
        if modality not in self._registry:
            raise ValueError(
                f"Unknown modality: {modality}. "
                f"Available modalities: {list(self._registry.keys())}"
            )

        implementation_class = self._registry[modality]
        return implementation_class(**kwargs)
