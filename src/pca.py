"""Contraste de subsistemas y ponderaciones mediante PCA con Prince."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from copy import deepcopy
from logging import getLogger
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from prince import PCA as PCAPrince

from ._constantes import NIVELES_CATEGORIA, NIVELES_VARIABLE, TOLERANCIA_NUMERICA
from ._preprocesamiento import obtener_matriz, preparar_matriz, tratar_faltantes
from ._tipos import TipoTratamientoFaltantes, Variable
from .hiperparametros import ParametrosContribuciones, ParametrosPCA

if TYPE_CHECKING:
    from .icc import ICC

logger = getLogger(__name__)


class PCA:
    """
    Análisis de Componentes Principales sobre indicadores o puntajes de categoría.

    Parameters
    ----------
    padre : ICC
        Instancia del estudio.

    Attributes
    ----------
    componentes, coeficientes, cargas : pandas.DataFrame or None
        Puntajes territoriales, vectores propios y cargas de las componentes obtenidas.
    autovalores, varianza_explicada, varianza_acumulada : pandas.Series or None
        Espectro de rango numérico positivo y sus proporciones de varianza.
    medias, desviaciones : pandas.Series or None
        Propiedades del escalador de Prince con divisor n (ddof=0).
    modelo : prince.PCA or None
        Modelo del espectro completo, incluida la estandarización.
    """

    # Estudio compartido con las demás etapas
    padre: ICC

    # Resultados públicos del PCA
    componentes: pd.DataFrame | None
    unidades_excluidas: tuple[str, ...]
    modelo: PCAPrince | None

    # Selección y signos propios del ICC
    # Las estadísticas se derivan de Prince
    _posiciones_espectro: list[int]
    _signos_componentes: pd.Series
    _niveles_modelo: list[Hashable | None]

    def __init__(self, padre: ICC) -> None:
        """Inicializar el análisis de componentes principales del estudio."""
        self.padre = padre
        self._restablecer_resultados()

    def _restablecer_resultados(self) -> None:
        """Restablecer el modelo y los resultados propios del ICC."""
        self.componentes = None
        self.unidades_excluidas = ()
        self.modelo = None

        self._posiciones_espectro = []
        self._signos_componentes = pd.Series(dtype=float)
        self._niveles_modelo = list(NIVELES_VARIABLE)

    def _formatear_espectro(
        self, valores: NDArray[np.float64], nombre: str
    ) -> pd.Series:
        """Presentar únicamente el espectro de rango numérico positivo."""
        nombres = pd.Index(
            [f"CP{numero + 1}" for numero in range(len(self._posiciones_espectro))],
            name="Componente",
        )

        valores_validos = np.asarray(valores, dtype=float)[self._posiciones_espectro]

        return pd.Series(
            valores_validos,
            index=nombres,
            name=nombre,
        )

    @property
    def autovalores(self) -> pd.Series | None:
        """
        Obtener el espectro positivo del modelo ajustado.

        Returns
        -------
        pandas.Series or None
            Autovalores con divisor n, indexados por componente. None sin ajuste.
        """
        if self.modelo is None:
            return None

        return self._formatear_espectro(self.modelo.eigenvalues_, "Autovalor")

    @property
    def varianza_explicada(self) -> pd.Series | None:
        """
        Obtener las fracciones de varianza del espectro positivo.

        Returns
        -------
        pandas.Series or None
            Proporción entre cero y uno por componente. None sin ajuste.
        """
        if self.modelo is None:
            return None

        return self._formatear_espectro(
            self.modelo.percentage_of_variance_ / 100, "Varianza explicada"
        )

    @property
    def varianza_acumulada(self) -> pd.Series | None:
        """
        Obtener las fracciones acumuladas para auditar el corte.

        Returns
        -------
        pandas.Series or None
            Varianza acumulada del espectro positivo, con valor final uno.
            None sin ajuste.
        """
        if self.modelo is None:
            return None

        resultado = self._formatear_espectro(
            self.modelo.cumulative_percentage_of_variance_ / 100, "Varianza acumulada"
        ).clip(upper=1.0)

        resultado.iloc[-1] = 1.0
        return resultado

    def _variables_modelo(self) -> pd.MultiIndex:
        """Recuperar los identificadores de indicadores o categorías del ajuste."""
        if self.modelo is None:
            raise RuntimeError("Primero construya el PCA.")

        return pd.MultiIndex.from_tuples(
            self.modelo.feature_names_in_, names=self._niveles_modelo
        )

    def _formatear_variables(self, valores: pd.DataFrame) -> pd.DataFrame:
        """Aplicar la selección y los identificadores del ICC a una salida de Prince."""
        posiciones = self._posiciones_espectro[: len(self._signos_componentes)]
        return pd.DataFrame(
            valores.to_numpy()[:, posiciones],
            index=self._variables_modelo(),
            columns=self._signos_componentes.index,
        )

    @property
    def coeficientes(self) -> pd.DataFrame | None:
        """
        Obtener los vectores propios retenidos y orientados.

        Returns
        -------
        pandas.DataFrame or None
            Coeficientes por variable y componente retenida. None sin ajuste.
        """
        if self.modelo is None:
            return None

        coordenadas = self._formatear_variables(self.modelo.column_coordinates_)
        posiciones = self._posiciones_espectro[: len(self._signos_componentes)]
        autovalores = np.asarray(self.modelo.eigenvalues_)[posiciones]

        return coordenadas.div(np.sqrt(autovalores), axis=1).mul(
            self._signos_componentes, axis=1
        )

    @property
    def cargas(self) -> pd.DataFrame | None:
        """
        Obtener las correlaciones por variable y componente principal.

        Returns
        -------
        pandas.DataFrame or None
            Correlaciones de Prince con la orientación de las componentes
            retenidas. None sin ajuste.
        """
        if self.modelo is None:
            return None

        return self._formatear_variables(self.modelo.column_correlations).mul(
            self._signos_componentes, axis=1
        )

    @property
    def medias(self) -> pd.Series | None:
        """
        Obtener las medias utilizadas por el escalador de Prince.

        Returns
        -------
        pandas.Series or None
            Media de ajuste por variable. None sin ajuste.
        """
        if self.modelo is None:
            return None

        return pd.Series(
            self.modelo.scaler_.mean_, index=self._variables_modelo(), copy=True
        )

    @property
    def desviaciones(self) -> pd.Series | None:
        """
        Obtener las escalas utilizadas por el escalador de Prince.

        Returns
        -------
        pandas.Series or None
            Desviaciones con divisor n por variable. None sin ajuste.
        """
        if self.modelo is None:
            return None

        return pd.Series(
            self.modelo.scaler_.scale_, index=self._variables_modelo(), copy=True
        )

    # =====================================================================================================
    # AJUSTE PCA
    # =====================================================================================================

    def construir_pca(
        self,
        *,
        varianza_minima: float = 0.9,
        tipo_tratamiento: TipoTratamientoFaltantes = "exigir_completos",
        matriz: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Ajustar PCA y seleccionar por varianza acumulada.

        Parameters
        ----------
        varianza_minima : float, default=0.9
            Proporción objetivo entre 0 y 1. Se retiene el menor número positivo
            de componentes que la alcanza, excluyendo direcciones de rango nulo.
        tipo_tratamiento : {'exigir_completos', 'excluir_incompletos'}, default='exigir_completos'
            Rechazar ausencias o ajustar únicamente sobre filas completas.
        matriz : pandas.DataFrame, optional
            Puntajes alternativos. Por defecto toma la selección o matriz normalizada.

        Returns
        -------
        pandas.DataFrame
            Coordenadas de las comunas utilizadas en el ajuste.
        """
        if not np.isfinite(varianza_minima) or not 0 <= varianza_minima <= 1:
            raise ValueError("varianza_minima debe estar entre 0 y 1.")

        original = obtener_matriz(self.padre, matriz)
        datos = tratar_faltantes(original, tipo_tratamiento)
        constantes = datos.nunique().le(1)
        if constantes.any():
            raise ValueError(
                f"Variables sin variación en el ajuste: {list(datos.columns[constantes])}."
            )

        componentes = self._ajustar_modelo(datos, varianza_minima)
        self.unidades_excluidas = tuple(
            original.index.difference(datos.index, sort=False)
        )

        logger.debug(
            "PCA: %d unidades, %d componentes; unidades excluidas: %s",
            len(datos),
            componentes.shape[1],
            self.unidades_excluidas,
        )

        if self is self.padre.pca:
            self.padre._restablecer_desde("pca")
            self.padre._sincronizar_seleccion(matriz)
            self.padre.hiperparametros.pca = deepcopy(
                ParametrosPCA(
                    varianza_minima=varianza_minima,
                    tipo_tratamiento=tipo_tratamiento,
                )
            )
            self.padre.ejecucion.matriz_pca = deepcopy(matriz)

        return componentes

    def construir_pca_por_categoria(self, *, varianza_minima: float = 0.9) -> PCA:
        """
        Ajustar un PCA independiente sobre los puntajes por categoría del índice.

        Parameters
        ----------
        varianza_minima : float, default=0.9
            Proporción de varianza acumulada requerida para retener componentes.

        Returns
        -------
        PCA
            Ajuste con componentes, cargas, espectro y contribuciones consultables
            mediante la misma API. Sus identificadores son (Subsistema, Categoría).

        Notes
        -----
        Utiliza las comunas con índice global observado y exige sus puntajes de
        categoría completos, sin imputación. Centra y estandariza con divisor n,
        conserva la orientación de signos y el corte del ajuste de indicadores.
        El resultado conserva sus propias estadísticas. El PCA de indicadores,
        los índices y los registros del estudio permanecen intactos.
        """
        if not np.isfinite(varianza_minima) or not 0 <= varianza_minima <= 1:
            raise ValueError("varianza_minima debe estar entre 0 y 1.")

        categorias = self.padre.indices.por_categoria
        indice = self.padre.indices.global_competitividad
        if categorias is None or indice is None:
            raise RuntimeError("Primero calcule el índice global y sus categorías.")

        if (
            not isinstance(categorias.columns, pd.MultiIndex)
            or list(categorias.columns.names) != NIVELES_CATEGORIA
        ):
            raise ValueError(f"Se requieren columnas {tuple(NIVELES_CATEGORIA)}.")

        datos = preparar_matriz(categorias.loc[indice.dropna().index])
        datos = tratar_faltantes(datos, "exigir_completos")
        constantes = datos.nunique().le(1)
        if constantes.any():
            raise ValueError(
                f"Categorías sin variación en el ajuste: {list(datos.columns[constantes])}."
            )

        resultado = PCA(self.padre)
        resultado._ajustar_modelo(datos, varianza_minima)
        resultado.unidades_excluidas = tuple(
            categorias.index.difference(datos.index, sort=False)
        )
        return resultado

    def _ajustar_modelo(
        self, matriz_completa_datos: pd.DataFrame, varianza_minima: float
    ) -> pd.DataFrame:
        """Ajustar Prince con su escala nativa y seleccionar las componentes útiles."""
        modelo = PCAPrince(
            n_components=min(matriz_completa_datos.shape),
            rescale_with_mean=True,
            rescale_with_std=True,
            engine="scipy",
        )
        modelo.fit(matriz_completa_datos)
        espectro = np.asarray(modelo.eigenvalues_, dtype=float)

        # Las direcciones numéricamente nulas no deben contar como componentes
        positivas = np.flatnonzero(espectro > TOLERANCIA_NUMERICA)
        autovalores = espectro[positivas]

        # Obtenemos la cantidad de componentes para alcanzar la varianza acumulada mínima
        acumulada = np.minimum(
            np.asarray(modelo.cumulative_percentage_of_variance_, dtype=float)[
                positivas
            ]
            / 100,
            1.0,
        )
        acumulada[-1] = 1.0  # Permite alcanzar el objetivo 1 pese al redondeo
        cantidad_minima = min(
            int(np.searchsorted(acumulada, varianza_minima)) + 1, len(autovalores)
        )

        posiciones = positivas[:cantidad_minima]
        nombres = pd.Index(
            [f"CP{numero + 1}" for numero in range(len(autovalores))], name="Componente"
        )

        coeficientes = modelo.column_coordinates_.to_numpy()[:, posiciones] / np.sqrt(
            autovalores[:cantidad_minima]
        )

        # Fijamos los signos de cada eje
        pivotes = np.argmax(np.abs(coeficientes), axis=0)
        signos = np.where(
            coeficientes[pivotes, np.arange(cantidad_minima)] < 0, -1.0, 1.0
        )

        # Guardamos el modelo PCA completo
        self.modelo = modelo
        self._niveles_modelo = list(matriz_completa_datos.columns.names)
        self._posiciones_espectro = positivas.tolist()
        self._signos_componentes = pd.Series(signos, index=nombres[:cantidad_minima])

        self.componentes = self._proyectar(matriz_completa_datos)
        return self.componentes.copy()

    def _proyectar(self, datos: pd.DataFrame) -> pd.DataFrame:
        """Proyectar por comuna y aplicar los nombres y signos del ICC."""
        if self.modelo is None:
            raise RuntimeError("Primero construya el PCA.")

        coordenadas = self.modelo.row_coordinates(datos)
        posiciones = self._posiciones_espectro[: len(self._signos_componentes)]

        return pd.DataFrame(
            coordenadas.to_numpy()[:, posiciones] * self._signos_componentes.to_numpy(),
            index=datos.index,
            columns=self._signos_componentes.index,
        )

    def obtener_pesos(self) -> pd.Series:
        """
        Obtener contribuciones de variables ponderadas por varianza explicada.

        Returns
        -------
        pandas.Series
            Pesos globales no negativos que suman uno: promedio de las
            contribuciones a cada componente retenida, ponderado por su varianza.
            Los índices normalizan estos pesos dentro de categoría y fuente.
        """
        varianza_explicada = self.varianza_explicada
        if self.modelo is None or varianza_explicada is None:
            raise RuntimeError("Primero construya el PCA.")

        contribuciones = self._formatear_variables(self.modelo.column_contributions_)
        proporciones = varianza_explicada.loc[contribuciones.columns]
        pesos = (
            contribuciones.mul(proporciones, axis=1).sum(axis=1) / proporciones.sum()
        )

        return pesos.rename("Peso PCA")

    def obtener_contribuciones(
        self,
        nivel: Literal["variable", "subsistema", "categoria"] = "subsistema",
        *,
        categorias: Mapping[Variable, str] | None = None,
    ) -> pd.DataFrame:
        """
        Obtiene la proporción de cada componente principal correspondiente a
        cada variable, subsistema o categoría.

        Parameters
        ----------
        nivel : {'variable', 'subsistema', 'categoria'}, default='subsistema'
            Nivel conceptual a contrastar con las componentes.
        categorias : mapping, optional
            Asignaciones alternativas para un escenario. Por defecto se utiliza
            el nivel Categoría del MultiIndex.

        Returns
        -------
        pandas.DataFrame
            Contribuciones que suman uno por componente.
        """
        if self.modelo is None:
            raise RuntimeError("Primero construya el PCA.")

        resultado = self._formatear_variables(self.modelo.column_contributions_)
        categorias_solicitadas = categorias

        if nivel == "subsistema":
            resultado = resultado.groupby(level="Subsistema", sort=False).sum()
        elif nivel == "categoria":
            if self._niveles_modelo == NIVELES_CATEGORIA:
                if categorias is not None:
                    raise ValueError("El ajuste ya identifica sus categorías.")

                return resultado

            variables = [Variable.desde_tupla(clave) for clave in resultado.index]
            if categorias is None:
                categorias = {
                    variable: variable.categoria
                    for variable in variables
                    if isinstance(variable.categoria, str)
                    and variable.categoria.strip()
                }

            if set(categorias) != set(variables):
                raise ValueError("Complete Categoría para cada variable del PCA.")

            if any(
                not isinstance(valor, str) or not valor.strip()
                for valor in categorias.values()
            ):
                raise ValueError("Las categorías del PCA no pueden estar vacías.")

            resultado.index = pd.MultiIndex.from_tuples(
                [(variable.subsistema, categorias[variable]) for variable in variables],
                names=NIVELES_CATEGORIA,
            )
            resultado = resultado.groupby(level=NIVELES_CATEGORIA, sort=False).sum()

        elif nivel != "variable":
            raise ValueError("nivel debe ser 'variable', 'subsistema' o 'categoria'.")

        if self is self.padre.pca:
            self.padre.hiperparametros.contribuciones = deepcopy(
                ParametrosContribuciones(nivel=nivel, categorias=categorias_solicitadas)
            )

        return resultado

    def obtener_contribuciones_relativas(
        self,
        nivel: Literal["subsistema", "categoria"] = "subsistema",
        *,
        categorias: Mapping[Variable, str] | None = None,
    ) -> pd.DataFrame:
        """
        Comparar la contribución de cada grupo con su proporción de columnas.

        Parameters
        ----------
        nivel : {'subsistema', 'categoria'}, default='subsistema'
            Agrupación conceptual de las columnas utilizadas en el ajuste.
        categorias : mapping, optional
            Asignaciones alternativas para un PCA de indicadores, con las mismas
            condiciones que en obtener_contribuciones. Por defecto utiliza sus
            metadatos. Un PCA de categorías conserva las categorías del ajuste.

        Returns
        -------
        pandas.DataFrame
            Contribuciones divididas por el número de columnas de cada grupo
            sobre el total ajustado. Son adimensionales, con referencia uno.

        Notes
        -----
        Un valor mayor que uno indica una contribución superior a la proporcional
        al tamaño del grupo. En un PCA de categorías, cada columna cuenta una
        categoría. En un PCA de indicadores, cada columna cuenta un indicador.
        La suma por componente, ponderada por las proporciones de columnas de
        los grupos, es uno. Los resultados no se expresan como porcentajes.
        """
        if nivel not in ("subsistema", "categoria"):
            raise ValueError("nivel debe ser 'subsistema' o 'categoria'.")

        contribuciones = self.obtener_contribuciones(nivel=nivel, categorias=categorias)
        columnas = self._variables_modelo()
        metadatos = columnas.to_frame(index=False)
        if nivel == "categoria" and categorias is not None:
            metadatos["Categoría"] = [
                categorias[Variable.desde_tupla(clave)] for clave in columnas
            ]

        niveles = ["Subsistema"] if nivel == "subsistema" else NIVELES_CATEGORIA
        proporciones = metadatos.groupby(niveles, sort=False).size() / len(columnas)
        return contribuciones.div(proporciones, axis=0)

    def transformar(self, matriz: pd.DataFrame) -> pd.DataFrame:
        """
        Aplicar el ajuste PCA existente a una matriz, sin reestimar sus parámetros.

        Parameters
        ----------
        matriz : pandas.DataFrame
            Puntajes de evaluación con exactamente las variables del ajuste.

        Returns
        -------
        pandas.DataFrame
            Componentes con NaN para filas que contienen ausencias.
        """
        if self.modelo is None:
            raise RuntimeError("Primero construya el PCA.")

        datos = (
            preparar_matriz(matriz, permitir_nan=True)
            if self._niveles_modelo == NIVELES_CATEGORIA
            else obtener_matriz(self.padre, matriz)
        )
        variables = self._variables_modelo()
        if set(datos.columns) != set(variables):
            raise ValueError("Las variables de evaluación no coinciden con el ajuste.")

        return self._proyectar(datos.loc[:, variables])
