"""Diagnóstico de correlaciones y selección de variables menos redundantes."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from logging import getLogger
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from . import _preprocesamiento
from ._tipos import TipoTratamientoReduccion, Variable
from .hiperparametros import ParametrosSeleccion

if TYPE_CHECKING:
    from .icc import ICC

logger = getLogger(__name__)


class Reduccion:
    """
    Estudiar relaciones entre todas las variables normalizadas
    para seleccionar las menos redundantes.

    Parameters
    ----------
    padre : ICC
        Instancia del estudio.

    Notes
    -----
    Las matrices de asociación identifican un indicador en cada eje mediante
    (Subsistema, Fuente, Variable, Sentido, Categoría). Los nombres de estos niveles aparecen tanto
    en filas como en columnas.
    """

    # Selección pública que consumen PCA, clustering, índices y robustez.
    matriz_seleccionada: pd.DataFrame | None

    # Diagnósticos públicos para revisar relaciones y decidir exclusiones
    matriz_correlacion: pd.DataFrame | None
    informacion_mutua: pd.DataFrame | None
    pares_correlacion: pd.DataFrame
    pares_informacion: pd.DataFrame

    def __init__(self, padre: ICC) -> None:
        """Inicializar el diagnóstico de redundancias del estudio."""
        self.padre = padre
        self._restablecer_resultados()

    def _restablecer_resultados(self) -> None:
        """Restablecer matrices, pares candidatos y selección de variables."""
        self.matriz_seleccionada = None
        self.matriz_correlacion = None
        self.pares_correlacion = pd.DataFrame()
        self.informacion_mutua = None
        self.pares_informacion = pd.DataFrame()

    @property
    def variables_seleccionadas(self) -> tuple[Variable, ...]:
        """Identificadores de la matriz seleccionada actual."""
        if self.matriz_seleccionada is None:
            return ()
        return tuple(cast(list[Variable], self.matriz_seleccionada.columns.to_list()))

    @property
    def informacion_normalizada(self) -> pd.DataFrame | None:
        """Información relativa derivada de los nats de la información mutua."""
        if self.informacion_mutua is None:
            return None
        return self._normalizar_informacion(self.informacion_mutua)[0]

    # =====================================================================================================
    # UTILIDADES
    # =====================================================================================================

    @staticmethod
    def _clave_variable(variable: Variable) -> tuple[str, ...]:
        """Ordenar identificadores sin depender de la disposición de las columnas."""
        return tuple(str(campo) for campo in variable)

    def _obtener_datos_reduccion(
        self, tipo_tratamiento: TipoTratamientoReduccion
    ) -> pd.DataFrame:
        """Obtener la matriz normalizada aplicando el tipo de tratamiento de ausencias."""
        datos = _preprocesamiento.obtener_matriz(
            self.padre, self.padre.matriz.matriz_completa_normalizada
        )

        match tipo_tratamiento:
            case "incluir_incompletos":
                return datos
            case "exigir_completos" | "excluir_incompletos":
                return _preprocesamiento.tratar_faltantes(datos, tipo_tratamiento)
            case _:
                raise ValueError(
                    "tipo_tratamiento debe ser 'incluir_incompletos', "
                    "'exigir_completos' o 'excluir_incompletos'."
                )

    @staticmethod
    def _contar_observaciones_pares(datos: pd.DataFrame) -> pd.DataFrame:
        """Contar observaciones compartidas para cada par de variables."""
        observadas = datos.notna().astype("int64")
        return observadas.T.dot(observadas)

    @staticmethod
    def _validar_parametros(
        umbral: float | None, minimo: int, *, normalizado: bool = True
    ) -> None:
        """Validar el mínimo de observaciones y el umbral del diagnóstico."""
        if not isinstance(minimo, int) or minimo < 2:
            raise ValueError(
                "min_observaciones debe ser un entero mayor o igual a dos."
            )

        if umbral is not None and (
            not np.isfinite(umbral) or umbral < 0 or (normalizado and umbral > 1)
        ):
            raise ValueError("Umbral inválido para la escala seleccionada.")

    @staticmethod
    def _ordenar_pares(
        valores_pares: pd.DataFrame,
        observaciones_pares: pd.DataFrame,
        umbral: float | None,
        *,
        absoluto: bool,
    ) -> pd.DataFrame:
        """Listar pares que superan el umbral junto con su tamaño muestral."""
        registros: list[dict[str, object]] = []
        for posicion_a, variable_a in enumerate(valores_pares.columns):
            for posicion_b in range(posicion_a + 1, len(valores_pares.columns)):
                valor = float(cast(float, valores_pares.iat[posicion_a, posicion_b]))
                magnitud = abs(valor) if absoluto else valor

                if np.isfinite(valor) and (umbral is None or magnitud >= umbral):
                    registros.append(
                        {
                            "variable_a": variable_a,
                            "variable_b": valores_pares.columns[posicion_b],
                            "valor": valor,
                            "magnitud": magnitud,
                            "observaciones": int(
                                cast(
                                    int, observaciones_pares.iat[posicion_a, posicion_b]
                                )
                            ),
                        }
                    )

        return pd.DataFrame(
            registros,
            columns=["variable_a", "variable_b", "valor", "magnitud", "observaciones"],
        ).sort_values("magnitud", ascending=False, ignore_index=True)

    # =====================================================================================================
    # ANÁLISIS DE CORRELACIÓN
    # =====================================================================================================

    def analisis_correlacion(
        self,
        umbral: float,
        *,
        min_observaciones: int = 2,
        tipo_tratamiento: TipoTratamientoReduccion = "incluir_incompletos",
    ) -> pd.DataFrame:
        """
        Calcular correlación de Pearson y ordenar los pares candidatos.

        Parameters
        ----------
        umbral : float
            Correlación absoluta mínima, entre 0 y 1, para señalar candidatos.
        min_observaciones : int, default=2
            Mínimo de observaciones comunes por par.
        tipo_tratamiento : {'incluir_incompletos', 'excluir_incompletos', 'exigir_completos'}, default='incluir_incompletos'
            Con 'incluir_incompletos' se conservan las filas con NaN y cada
            correlación usa las observaciones disponibles en ambas variables.
            La matriz puede no ser semidefinida positiva. Las otras modalidades
            excluyen filas incompletas o rechazan las ausencias.

        Returns
        -------
        pandas.DataFrame
            Correlaciones. Los pares candidatos se guardan en pares_correlacion;
            las variables no se eliminan automáticamente.
        """
        self._validar_parametros(umbral, min_observaciones)

        datos = self._obtener_datos_reduccion(tipo_tratamiento)
        correlacion = datos.corr(min_periods=min_observaciones)

        self.matriz_correlacion = correlacion
        observaciones = self._contar_observaciones_pares(datos)
        self.pares_correlacion = self._ordenar_pares(
            correlacion, observaciones, umbral, absoluto=True
        )
        self.padre.hiperparametros.correlacion = {
            "umbral": umbral,
            "min_observaciones": min_observaciones,
            "tipo_tratamiento": tipo_tratamiento,
        }

        return correlacion.copy()

    # =====================================================================================================
    # ANÁLISIS DE INFORMACIÓN
    # =====================================================================================================

    def analisis_informacion(
        self,
        *,
        n_neighbors: int = 3,
        semilla: int | None = 0,
        normalizar: bool = True,
        umbral: float | None = None,
        min_observaciones: int = 4,
        tipo_tratamiento: TipoTratamientoReduccion = "incluir_incompletos",
    ) -> pd.DataFrame:
        """Estimar información mutua continua mediante vecinos cercanos.

        Parameters
        ----------
        n_neighbors : int, default=3
            Vecinos del estimador; entero positivo, menor que la muestra por par.
        semilla : int, optional, default=0
            Semilla de las perturbaciones que resuelven empates. None no la fija.
        normalizar : bool, default=True
            Con True, dividir por el máximo entre pares distintos estimables;
            un máximo nulo conserva ceros. Con False, devolver nats.
        umbral : float, optional
            Corte de candidatos. Sin corte se listan todos los pares estimables.
            En nats no hay una cota máxima universal.
        min_observaciones : int, default=4
            Mínimo de observaciones comunes; se exige además n_neighbors + 1.
        tipo_tratamiento : {'incluir_incompletos', 'excluir_incompletos', 'exigir_completos'}, default='incluir_incompletos'
            Con 'incluir_incompletos' se conservan las filas con NaN y cada
            asociación usa las observaciones disponibles en ambas variables.
            Las otras modalidades excluyen filas incompletas o rechazan ausencias.

        Returns
        -------
        pandas.DataFrame
            Estimaciones simétricas. Diagonal, pares constantes o sin suficientes
            observaciones quedan como NaN en ambas escalas.

        Notes
        -----
        La escala relativa depende del conjunto de variables; un valor de uno
        no garantiza dependencia fuerte ni equivale a una correlación de uno.
        informacion_mutua conserva los nats e informacion_normalizada se deriva
        al consultarla. El divisor se registra a nivel DEBUG, con None si no hay
        pares estimables. Cada pareja se estima una sola vez.
        """
        self._validar_parametros(umbral, min_observaciones, normalizado=normalizar)
        self._validar_estimador_informacion(n_neighbors, semilla)

        datos = self._obtener_datos_reduccion(tipo_tratamiento)
        mutua = self._calcular_informacion(
            datos, max(min_observaciones, n_neighbors + 1), n_neighbors, semilla
        )
        normalizada, maximo = self._normalizar_informacion(mutua)

        self.informacion_mutua = mutua
        logger.debug("Máximo de información mutua entre pares estimables: %s", maximo)
        observaciones = self._contar_observaciones_pares(datos)

        resultado = normalizada if normalizar else mutua
        self.pares_informacion = self._ordenar_pares(
            resultado, observaciones, umbral, absoluto=False
        )
        self.padre.hiperparametros.informacion = {
            "n_neighbors": n_neighbors,
            "semilla": semilla,
            "normalizar": normalizar,
            "umbral": umbral,
            "min_observaciones": min_observaciones,
            "tipo_tratamiento": tipo_tratamiento,
        }
        return resultado.copy()

    @staticmethod
    def _validar_estimador_informacion(n_neighbors: int, semilla: int | None) -> None:
        """Validar vecinos y semilla antes de invocar el estimador."""
        if (
            isinstance(n_neighbors, bool)
            or not isinstance(n_neighbors, int)
            or n_neighbors < 1
        ):
            raise ValueError("n_neighbors debe ser un entero positivo.")
        if semilla is not None and (
            isinstance(semilla, bool)
            or not isinstance(semilla, int)
            or not 0 <= semilla < 2**32
        ):
            raise ValueError("semilla debe ser None o un entero entre 0 y 2**32 - 1.")

    @classmethod
    def _calcular_informacion(
        cls, datos: pd.DataFrame, minimo: int, n_neighbors: int, semilla: int | None
    ) -> pd.DataFrame:
        """Estimar cada par continuo en un orden estable."""
        mutua = pd.DataFrame(np.nan, index=datos.columns, columns=datos.columns)
        variables = cast(list[Variable], datos.columns.to_list())
        posiciones = sorted(
            range(len(variables)),
            key=lambda posicion: cls._clave_variable(variables[posicion]),
        )

        # La diagonal queda como NaN
        for indice, posicion_a in enumerate(posiciones):
            for posicion_b in posiciones[indice + 1 :]:
                pares = datos.iloc[:, [posicion_a, posicion_b]].dropna()
                if len(pares) < minimo:
                    continue

                valores = pares.to_numpy(dtype=float)
                if (np.ptp(valores, axis=0) == 0).any():
                    continue

                informacion = float(
                    mutual_info_regression(
                        valores[:, [0]],
                        valores[:, 1],
                        discrete_features=False,
                        n_neighbors=n_neighbors,
                        random_state=semilla,
                    )[0]
                )

                for fila, columna in (
                    (posicion_a, posicion_b),
                    (posicion_b, posicion_a),
                ):
                    mutua.iat[fila, columna] = informacion

        return mutua

    @staticmethod
    def _normalizar_informacion(
        mutua: pd.DataFrame,
    ) -> tuple[pd.DataFrame, float | None]:
        """Escalar por el máximo finito fuera de la diagonal."""
        valores = mutua.to_numpy(dtype=float)
        pares = valores[np.triu_indices_from(valores, k=1)]

        estimables = pares[np.isfinite(pares)]
        if not estimables.size:
            return mutua.copy(), None

        maximo = float(estimables.max())

        return (mutua / maximo if maximo > 0 else mutua.copy()), maximo

    # =====================================================================================================
    # SELECCIÓN DE VARIABLES
    # =====================================================================================================

    def seleccion_variables(
        self,
        *,
        excluir: Sequence[Variable] | pd.MultiIndex | None = None,
    ) -> pd.DataFrame:
        """
        Seleccionar todos los indicadores normalizados salvo exclusiones explícitas.

        Parameters
        ----------
        excluir : sequence of tuple or pandas.MultiIndex, optional
            Identificadores (subsistema, fuente, variable, sentido) a excluir del
            total normalizado. Sin exclusiones se seleccionan todas las variables.

        Returns
        -------
        pandas.DataFrame
            Selección que utilizarán PCA, clustering e índices, conservando
            intacta la matriz normalizada y su información de cobertura.
        """
        datos = self._obtener_datos_reduccion("incluir_incompletos")

        variables = cast(list[Variable], datos.columns.to_list())
        solicitadas: list[Variable] = [] if excluir is None else list(excluir)

        if len(solicitadas) != len(set(solicitadas)) or set(solicitadas) - set(
            variables
        ):
            raise ValueError(
                "La selección contiene variables repetidas o desconocidas."
            )

        excluidas = set(solicitadas)
        columnas = [variable for variable in variables if variable not in excluidas]
        if not columnas:
            raise ValueError("Debe conservar al menos una variable.")

        self.matriz_seleccionada = datos.loc[:, columnas].copy()
        self.padre._restablecer_desde("seleccion")
        self.padre.hiperparametros.seleccion = deepcopy(
            ParametrosSeleccion(
                excluir=None if excluir is None else list(excluir),
            )
        )

        return self.matriz_seleccionada.copy()

    @staticmethod
    def extraer_variables(
        tabla: pd.DataFrame,
        *,
        columnas: Sequence[str] = ("variable_a", "variable_b"),
    ) -> list[Variable]:
        """
        Extraer identificadores únicos de una tabla de pares revisada.

        Parameters
        ----------
        tabla : pandas.DataFrame
            Filas elegidas de pares_correlacion o pares_informacion, por ejemplo
            mediante head(N) o iloc. Se respeta su orden, sin reordenar puntajes.
        columnas : sequence of str, default=('variable_a', 'variable_b')
            Columnas de identificadores a extraer. Permite elegir un solo extremo
            de cada par en lugar de incluir ambos.

        Returns
        -------
        list of tuple
            Identificadores (subsistema, fuente, variable, sentido, categoría), sin repetidos
            y en orden de aparición por fila. Una tabla vacía devuelve [].

        Notes
        -----
        No decide descartes ni modifica la selección o los hiperparámetros.
        Revisar la lista antes de pasarla a seleccion_variables(excluir=...).
        """
        if (
            isinstance(columnas, str)
            or not columnas
            or len(set(columnas)) != len(columnas)
        ):
            raise ValueError(
                "columnas debe contener nombres distintos de identificadores."
            )

        if tabla.columns.has_duplicates or set(columnas) - set(tabla.columns):
            raise ValueError(
                "La tabla no contiene columnas únicas para los identificadores solicitados."
            )

        variables: list[Variable] = []
        vistas: set[Variable] = set()
        for fila in tabla.loc[:, list(columnas)].itertuples(index=False, name=None):
            for identificador in fila:
                if (
                    not isinstance(identificador, tuple)
                    or len(identificador) != 5
                    or not all(isinstance(campo, str) for campo in identificador[:3])
                    or not (
                        identificador[3] is None or isinstance(identificador[3], str)
                    )
                    or not (
                        identificador[4] is None
                        or isinstance(identificador[4], str)
                        or isinstance(identificador[4], float)
                        and np.isnan(identificador[4])
                    )
                ):
                    raise ValueError(
                        "Cada variable debe ser un identificador de cinco atributos."
                    )

                variable = cast(Variable, identificador)
                if variable not in vistas:
                    vistas.add(variable)
                    variables.append(variable)

        return variables
