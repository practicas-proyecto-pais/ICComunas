"""Tipos compartidos por los componentes del análisis."""

from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from typing import Literal

# Data


"""Variable del ICC en formato tupla."""
type TuplaVariable = tuple[str, str, str, str | None, str | None]


@dataclass(frozen=True, slots=True)
class Variable:
    """
    Identificar un indicador mediante sus metadatos.

    Parameters
    ----------
    subsistema, fuente, nombre : str
        Subsistema, tipo de fuente e identificador del indicador.
    sentido, categoria : str, optional
        Orientación y categoría conceptual. Los valores ausentes se representan
        como None en la instancia y como NaN en los niveles del MultiIndex.
    """

    # Identidad pública utilizada como clave en la configuración del análisis
    subsistema: str
    fuente: str
    nombre: str
    sentido: str | None = None
    categoria: str | None = None

    def __post_init__(self) -> None:
        """Validar los atributos y unificar los metadatos ausentes."""
        if not all(
            isinstance(campo, str)
            for campo in (self.subsistema, self.fuente, self.nombre)
        ):
            raise ValueError("Los primeros tres atributos deben ser textos.")

        for atributo in ("sentido", "categoria"):
            valor = getattr(self, atributo)
            if isinstance(valor, float) and isnan(valor):
                object.__setattr__(self, atributo, None)
            elif valor is not None and not isinstance(valor, str):
                raise ValueError(
                    "El sentido y la categoría deben ser textos o ausentes."
                )

    @classmethod
    def desde_tupla(cls, identificador: object) -> Variable:
        """
        Crear una variable a partir de una clave del MultiIndex.

        Parameters
        ----------
        identificador : tuple
            Subsistema, fuente, nombre, sentido y categoría, en ese orden.

        Returns
        -------
        Variable
            Identificador con atributos explícitos y ausencias normalizadas.
        """
        if not isinstance(identificador, tuple) or len(identificador) != 5:
            raise ValueError(
                "Cada variable debe ser un identificador de cinco atributos."
            )

        return cls(*identificador)

    def como_tupla(self) -> TuplaVariable:
        """
        Obtener la clave correspondiente a los cinco niveles del MultiIndex.

        Returns
        -------
        tuple
            Subsistema, fuente, nombre, sentido y categoría, en ese orden.
        """
        return self.subsistema, self.fuente, self.nombre, self.sentido, self.categoria


"""Sentido de mejora del indicador: positivo o negativo."""
type Sentido = Literal["positivo", "negativo"]


"""Valor escalar o ausente de un metadato."""
type ValorMetadato = str | int | float | None


"""Metadatos asociados a un diccionario JSON."""
type Metadatos = dict[str, dict[str, ValorMetadato]]


# Tratamiento de datos


"""Tratamiento de datos inválidos: error o valor faltante."""
type TipoDatoInvalido = Literal["error", "faltante"]


"""Tipo de tratamiento para trabajar con matrices que incluyen valores NaN."""
type TipoTratamientoFaltantes = Literal["exigir_completos", "excluir_incompletos"]


"""
Tipo de tratamiento para trabajar con matrices que incluyen
valores NaN (estudio de reducción).
"""
type TipoTratamientoReduccion = Literal[
    "incluir_incompletos", "exigir_completos", "excluir_incompletos"
]


"""Tratamiento de valores ausentes al agregar indicadores e índices."""
type TipoTratamientoFaltantesIndices = Literal["propagar", "error", "renormalizar"]


"""Categoría agrupada como (Subsistema, Categoría)."""
type Categoria = tuple[str, str]


"""Categoría agrupada como (Subsistema, Categoría, Fuente)."""
type CategoriaPorFuente = tuple[str, str, str]
