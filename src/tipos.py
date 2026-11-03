"""Tipos compartidos por los componentes del análisis."""

from pathlib import Path
from typing import Literal


# Data


"""Ruta de archivos"""
type Ruta = str | Path


"""Identificador formado por subsistema, fuente, nombre y sentido declarado"""
type Variable = tuple[str, str, str, str | None]


"""Sentido de mejora del indicador: positivo o negativo"""
type Sentido = Literal["positivo", "negativo"]


"""Valor escalar o ausente de un metadato"""
type ValorMetadato = str | int | float | None


"""Metadatos asociados a un diccionario JSON"""
type Metadatos = dict[str, dict[str, ValorMetadato]]


# Tratamiento de datos


"""Tratamiento de datos inválidos: error o valor faltante"""
type TipoDatoInvalido = Literal["error", "faltante"]


NIVELES_VARIABLE = ["Subsistema", "Fuente", "Variable", "Sentido"]
UNIDAD_TERRITORIAL = "Unidad Territorial"
NIVELES_CATEGORIA = ["Subsistema", "Categoría"]
