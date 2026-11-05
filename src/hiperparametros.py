"""Registro central de decisiones y argumentos del análisis ICC."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

import pandas as pd

from ._configuracion_indices import ConfiguracionIndices
from ._tipos import (
    TipoDatoInvalido,
    TipoTratamientoFaltantes,
    TipoTratamientoReduccion,
    Variable,
)

if TYPE_CHECKING:
    from .icc import ICC

type Escenario = HiperparametrosICC | ConfiguracionIndices | Callable[[ICC], pd.Series]
type EstimadorBootstrap = Callable[[pd.DataFrame, pd.DataFrame], pd.Series]


class ParametrosMatriz(TypedDict):
    incluir_externos: bool
    incluir_encuesta: bool
    invalidos: TipoDatoInvalido


class ParametrosNormalizacion(TypedDict):
    limites: Mapping[Variable, tuple[float, float]] | None
    constantes: Literal["excluir", "error"]


class ParametrosCorrelacion(TypedDict):
    umbral: float
    min_observaciones: int
    tipo_tratamiento: TipoTratamientoReduccion


class ParametrosInformacion(TypedDict):
    n_neighbors: int
    semilla: int | None
    normalizar: bool
    umbral: float | None
    min_observaciones: int
    tipo_tratamiento: TipoTratamientoReduccion


class ParametrosSeleccion(TypedDict):
    excluir: Sequence[Variable] | None


class ParametrosPCA(TypedDict):
    varianza_minima: float
    tipo_tratamiento: TipoTratamientoFaltantes
    matriz: pd.DataFrame | None


class ParametrosContribuciones(TypedDict):
    nivel: Literal["variable", "subsistema", "categoria"]
    categorias: Mapping[Variable, str] | None


class ParametrosBootstrap(TypedDict):
    n_muestras: int
    nivel_confianza: float
    semilla: int | None
    metodo_pesos: Literal["pca", "fijos"]
    varianza_minima: float
    tipo_tratamiento: TipoTratamientoFaltantes
    muestras_invalidas: Literal["error", "omitir"]
    configuracion: ConfiguracionIndices | None
    estimador: EstimadorBootstrap | None


class ParametrosSensibilidad(TypedDict):
    configuraciones: Mapping[str, Escenario]
    referencia: str


@dataclass
class HiperparametrosICC:
    """
    Guardar los argumentos de la última ejecución exitosa de cada etapa.

    Parameters
    ----------
    filtrar_nan : bool, default=False
        Filtrado aplicado durante la carga de los CSV.
    fuente_externa, fuente_interna : {'error', 'faltante'}, optional
        Política de la última preparación individual de cada fuente.
    matriz, normalizacion, correlacion, informacion, seleccion, pca : dict, optional
        Argumentos tipados de cada método. None indica una etapa no invocada.
    contribuciones : dict, optional
        Decisiones de contraste de las componentes principales.
    indices : ConfiguracionIndices, optional
        Categorías, ponderaciones y política de ausencias solicitadas.
    matriz_indices : pandas.DataFrame, optional
        Puntajes alternativos fijados para el cálculo de índices.
    metodo_pesos_indices : {'fijos', 'pca'}, default='fijos'
        Mantener pesos declarados o obtenerlos del PCA al recalcular índices.
    nivel_indices : {'categoria', 'subsistema', 'global'}, default='global'
        Último nivel de agregación solicitado, sin anticipar etapas posteriores.
    bootstrap, sensibilidad : dict, optional
        Argumentos del último análisis de robustez. Recalcular no los ejecuta.
    escenario_bootstrap : HiperparametrosICC, optional
        Decisiones alternativas del último bootstrap. None indica el principal.

    Notes
    -----
    Cada sección es un diccionario con claves y valores tipados. Los parámetros
    sobreviven a la invalidación de resultados. Una llamada fallida no los registra.
    Las matrices alternativas se conservan para poder repetirlas.
    """

    # Configuración de carga y preparación de las fuentes
    filtrar_nan: bool = False
    fuente_externa: TipoDatoInvalido | None = None
    fuente_interna: TipoDatoInvalido | None = None

    # Decisiones compartidas que ICC consume al recalcular las etapas
    matriz: ParametrosMatriz | None = None
    normalizacion: ParametrosNormalizacion | None = None
    correlacion: ParametrosCorrelacion | None = None
    informacion: ParametrosInformacion | None = None
    seleccion: ParametrosSeleccion | None = None
    pca: ParametrosPCA | None = None
    contribuciones: ParametrosContribuciones | None = None
    indices: ConfiguracionIndices | None = None
    matriz_indices: pd.DataFrame | None = None
    metodo_pesos_indices: Literal["fijos", "pca"] = "fijos"
    nivel_indices: Literal["categoria", "subsistema", "global"] = "global"

    # Atributos de robustez
    # Recalcular no ejecuta estos análisis
    bootstrap: ParametrosBootstrap | None = None
    escenario_bootstrap: HiperparametrosICC | None = None
    sensibilidad: ParametrosSensibilidad | None = None

    def copiar(self) -> HiperparametrosICC:
        """
        Crear una copia independiente para variar escenarios.

        Returns
        -------
        HiperparametrosICC
            Copia profunda de las secciones, mapeos y entradas alternativas.
        """
        return deepcopy(self)
