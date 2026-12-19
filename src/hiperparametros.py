"""Registro central de decisiones y argumentos del análisis ICC."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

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
    omitir: NotRequired[Sequence[Variable]]
    umbral: float
    min_observaciones: int
    tipo_tratamiento: TipoTratamientoReduccion


class ParametrosInformacion(TypedDict):
    omitir: NotRequired[Sequence[Variable]]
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


class ParametrosContribuciones(TypedDict):
    nivel: Literal["variable", "subsistema", "categoria"]
    categorias: Mapping[Variable, str] | None


class ParametrosClustering(TypedDict):
    n_grupos: int
    enlace: Literal["ward", "complete", "average", "single"]
    distancia: Literal["euclidean", "manhattan", "cosine"]
    logaritmos: Sequence[str] | None
    tipo_tratamiento: TipoTratamientoFaltantes


class ParametrosBootstrap(TypedDict):
    n_muestras: int
    nivel_confianza: float
    semilla: int | None
    metodo_pesos: Literal["pca", "fijos"]
    varianza_minima: float
    tipo_tratamiento: TipoTratamientoFaltantes
    muestras_invalidas: Literal["error", "omitir"]


class ParametrosSensibilidad(TypedDict):
    referencia: str


@dataclass
class HiperparametrosICC:
    """
    Guardar las decisiones metodológicas de cada etapa del ICC.

    Parameters
    ----------
    filtrar_nan : bool, default=False
        Filtrado aplicado durante la carga de los CSV.
    fuente_externa, fuente_encuesta : {'error', 'faltante'}, optional
        Política de la última preparación individual de cada fuente.
    matriz, normalizacion, correlacion, informacion, seleccion, pca : dict, optional
        Opciones tipadas de cada método. None indica una etapa no configurada.
    contribuciones : dict, optional
        Decisiones de contraste de las componentes principales.
    clustering : dict, optional
        Número de grupos, enlace, distancia, atributos con logaritmo y ausencias.
    indices : ConfiguracionIndices, optional
        Categorías, ponderaciones y política de ausencias solicitadas.
    metodo_pesos_indices : {'fijos', 'pca'}, default='fijos'
        Mantener pesos declarados o obtenerlos del PCA al recalcular índices.
    bootstrap, sensibilidad : dict, optional
        Opciones del último análisis de robustez. Recalcular no los ejecuta.

    Notes
    -----
    - Usar `copiar()` para preparar un escenario independiente.
    - Modificar las decisiones no actualiza los resultados, hay que llamar a
    `ICC.calcular` o `ICC.recalcular` para aplicarlas.
    - Los índices se configuran mediante `ConfiguracionIndices` y las demás etapas de
    análisis mediante sus diccionarios de opciones.
    - Las entradas alternativas y los escenarios se indican en `ICC.ejecucion`.
    - Los pesos derivados de PCA se consultan en `ICC.indices.pesos_variables`.
    """

    # Configuración de carga y preparación de las fuentes
    filtrar_nan: bool = False
    fuente_externa: TipoDatoInvalido | None = None
    fuente_encuesta: TipoDatoInvalido | None = None

    # Decisiones compartidas que ICC consume al recalcular las etapas
    matriz: ParametrosMatriz | None = None
    normalizacion: ParametrosNormalizacion | None = None
    correlacion: ParametrosCorrelacion | None = None
    informacion: ParametrosInformacion | None = None
    seleccion: ParametrosSeleccion | None = None
    pca: ParametrosPCA | None = None
    contribuciones: ParametrosContribuciones | None = None
    clustering: ParametrosClustering | None = None
    indices: ConfiguracionIndices | None = None
    metodo_pesos_indices: Literal["fijos", "pca"] = "fijos"

    # Atributos de robustez
    # Recalcular no ejecuta estos análisis
    bootstrap: ParametrosBootstrap | None = None
    sensibilidad: ParametrosSensibilidad | None = None

    def copiar(self) -> HiperparametrosICC:
        """
        Crear una copia independiente para variar escenarios.

        Returns
        -------
        HiperparametrosICC
            Copia profunda de las decisiones y sus mapeos.
        """
        return deepcopy(self)
