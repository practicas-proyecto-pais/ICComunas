"""Entradas y antecedentes necesarios para repetir una ejecución del ICC."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import pandas as pd

if TYPE_CHECKING:
    from ._configuracion_indices import ConfiguracionIndices
    from .hiperparametros import Escenario, EstimadorBootstrap, HiperparametrosICC


@dataclass
class EjecucionICC:
    """
    Conservar entradas alternativas y antecedentes separados de los hiperparámetros.

    Parameters
    ----------
    matriz_pca, matriz_indices : pandas.DataFrame, optional
        Entradas alternativas de las últimas llamadas exitosas. None indica
        utilizar la selección vigente o la matriz normalizada.
    nivel_indices : {'categoria', 'subsistema', 'global'}, optional
        Último nivel de índices alcanzado. Puede fijarse para un recálculo parcial.
        Sin un nivel previo, los índices configurados se calculan hasta el global.
    configuraciones_sensibilidad : mapping, optional
        Escenarios del último análisis de sensibilidad exitoso.
    escenario_bootstrap : HiperparametrosICC, optional
        Decisiones alternativas usadas antes del último bootstrap.
    configuracion_bootstrap : ConfiguracionIndices, optional
        Configuración de índices alternativa entregada al bootstrap.
    estimador_bootstrap : callable, optional
        Evaluador personalizado entregado al bootstrap.

    Notes
    -----
    Los resultados numéricos permanecen en las etapas de ICC. Este registro
    conserva entradas para reproducirlas, sin almacenar modelos ni índices.
    """

    # Entradas y alcance necesarios para repetir el análisis principal
    matriz_pca: pd.DataFrame | None = None
    matriz_indices: pd.DataFrame | None = None
    nivel_indices: Literal["categoria", "subsistema", "global"] | None = None

    # Entradas de los últimos análisis de robustez exitosos
    configuraciones_sensibilidad: Mapping[str, Escenario] | None = None
    escenario_bootstrap: HiperparametrosICC | None = None
    configuracion_bootstrap: ConfiguracionIndices | None = None
    estimador_bootstrap: EstimadorBootstrap | None = None

    def copiar(self) -> EjecucionICC:
        """
        Crear una copia independiente de las entradas y antecedentes.

        Returns
        -------
        EjecucionICC
            Registro aislado para repetir el análisis con otras entradas.
        """
        return deepcopy(self)
