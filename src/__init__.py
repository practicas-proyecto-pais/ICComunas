"""API de análisis del Índice de Competitividad Comunal."""

from ._tipos import Variable
from .hiperparametros import HiperparametrosICC
from .icc import ICC

__all__ = ["ICC", "HiperparametrosICC", "Variable"]
