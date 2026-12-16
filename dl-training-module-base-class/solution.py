import numpy as np


class Module:
    """
    A minimal version of torch.nn.Module: something layers can inherit
    from so a whole network's worth of learnable parameters, scattered
    across many nested layers, can be collected into a single flat list
    with one call, exactly what an optimizer needs to iterate over.
    """

    def __init__(self):
        self._parameters: dict[str, np.ndarray] = {}
        self._modules: dict[str, "Module"] = {}

    def register_parameter(self, name: str, value: np.ndarray) -> None:
        """Stores `value` under `name` in this module's own parameter dict."""
        if isinstance(value, Module):
            raise ValueError()
        self._parameters[name] = value

    def register_module(self, name: str, module: "Module") -> None:
        """Stores a CHILD Module under `name`, so its parameters are picked
        up too when parameters() is called on this (parent) module."""
        if not isinstance(module, Module):
            raise ValueError()
        self._modules[name] = module

    def parameters(self) -> list[np.ndarray]:
        """
        Returns a flat list of every parameter registered directly on this
        module, PLUS every parameter registered on every child module
        (and their children, recursively, to any depth).
        """
        params = list(self._parameters.values())
        for child in self._modules.values():
            params.extend(child.parameters())
        return params
