"""Tipos compartidos por los componentes del análisis."""

from pathlib import Path
from typing import Literal

# Data


"""Ruta de archivos"""
type Ruta = str | Path


"""Identificador formado por subsistema, fuente, nombre, sentido y categoría"""
type Variable = tuple[str, str, str, str | None, str | float | None]


"""Sentido de mejora del indicador: positivo o negativo"""
type Sentido = Literal["positivo", "negativo"]


"""Valor escalar o ausente de un metadato"""
type ValorMetadato = str | int | float | None


"""Metadatos asociados a un diccionario JSON"""
type Metadatos = dict[str, dict[str, ValorMetadato]]


# Tratamiento de datos


"""Tratamiento de datos inválidos: error o valor faltante"""
type TipoDatoInvalido = Literal["error", "faltante"]


"""Tipo de tratamiento para trabajar con matrices que incluyen valores NaN"""
type TipoTratamientoFaltantes = Literal["exigir_completos", "excluir_incompletos"]


"""
Tipo de tratamiento para trabajar con matrices que incluyen
valores NaN (estudio de reducción)
"""
type TipoTratamientoReduccion = Literal[
    "incluir_incompletos", "exigir_completos", "excluir_incompletos"
]


type TipoAgregacion = Literal["propagar", "error", "renormalizar"]


type Categoria = tuple[str, str]
