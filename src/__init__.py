"""API de análisis del Índice de Competitividad Comunal."""

from ._configuracion_indices import ConfiguracionIndices
from ._tipos import Variable
from .ejecucion import EjecucionICC
from .hiperparametros import HiperparametrosICC
from .icc import ICC

__all__ = [
    "ICC",
    "ConfiguracionIndices",
    "EjecucionICC",
    "HiperparametrosICC",
    "Variable",
]
