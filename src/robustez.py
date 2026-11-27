"""Sensibilidad metodológica y bootstrap con reajuste y evaluación separados."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd

from . import _preprocesamiento
from ._configuracion_indices import ConfiguracionIndices
from ._constantes import UNIDAD_TERRITORIAL
from ._tipos import TipoTratamientoFaltantes, Variable
from .hiperparametros import (
    Escenario,
    EstimadorBootstrap,
    HiperparametrosICC,
    ParametrosBootstrap,
    ParametrosSensibilidad,
)
from .indices import Indices
from .pca import PCA

if TYPE_CHECKING:
    from .icc import ICC


class AnalisisRobustez:
    """
    Evaluar la estabilidad de índices y rankings sin modificar el estudio base.

    Parameters
    ----------
    padre : ICC
        Instancia del estudio.

    Attributes
    ----------
    posiciones_remuestreo : pandas.DataFrame
        Posiciones de fila sorteadas, numeradas desde cero. Cada columna
        corresponde a una remuestra, con posibles repeticiones.
    unidades_ajuste : tuple of str
        Unidades originales en el orden al que se refieren las posiciones.
    """

    # Estudio compartido con las demás etapas
    padre: ICC

    # Resultados de los análisis de sensibilidad y bootstrap
    resultados_sensibilidad: pd.DataFrame
    resumen_bootstrap: pd.DataFrame

    # Índices calculados y filas sorteadas para reproducir las remuestras
    indices_bootstrap: pd.DataFrame
    posiciones_remuestreo: pd.DataFrame
    unidades_ajuste: tuple[str, ...]

    # Resultados para interpretar los ajustes y sus remuestras fallidas
    pesos_bootstrap: pd.DataFrame
    componentes_bootstrap: pd.Series
    fallos_bootstrap: pd.DataFrame
    parametros_bootstrap: dict[str, str | int | float | None]

    def __init__(self, padre: ICC) -> None:
        """Inicializar el análisis de robustez vinculado al estudio."""
        self.padre = padre
        self._restablecer_resultados()

    def _limpiar_bootstrap(self) -> None:
        """Restablecer resultados y parámetros del análisis bootstrap."""
        self.indices_bootstrap = pd.DataFrame()
        self.pesos_bootstrap = pd.DataFrame()
        self.posiciones_remuestreo = pd.DataFrame()
        self.componentes_bootstrap = pd.Series(dtype=int)
        self.fallos_bootstrap = pd.DataFrame()
        self.resumen_bootstrap = pd.DataFrame()
        self.unidades_ajuste = ()
        self.parametros_bootstrap = {}

    def _restablecer_resultados(self) -> None:
        """Restablecer los resultados de sensibilidad y bootstrap del estudio."""
        self.resultados_sensibilidad = pd.DataFrame()
        self._limpiar_bootstrap()

    @property
    def rankings_bootstrap(self) -> pd.DataFrame:
        """
        Obtener los rankings derivados de los índices de cada remuestra.

        Returns
        -------
        pandas.DataFrame
            Posiciones descendentes por remuestra, con promedio para empates.
            Conserva las ausencias de los índices.
        """
        return self.indices_bootstrap.rank(ascending=False, method="average")

    # =====================================================================================================
    # UTILIDADES
    # =====================================================================================================

    def _obtener_matriz_evaluacion(self) -> pd.DataFrame:
        """Recuperar los puntajes utilizados en la construcción de los índices."""
        return _preprocesamiento.obtener_matriz(
            self.padre, self.padre.ejecucion.matriz_indices
        )

    @staticmethod
    def _validar_indice(valores: pd.Series, unidades: pd.Index) -> pd.Series:
        """Validar el índice devuelto y alinearlo con las unidades requeridas."""
        if not isinstance(valores, pd.Series):
            raise TypeError("El evaluador debe devolver una serie de índices.")

        if valores.index.has_duplicates or set(valores.index) != set(unidades):
            raise ValueError(
                "Cada evaluación debe conservar las mismas unidades originales."
            )

        resultado = pd.to_numeric(valores.reindex(unidades), errors="raise").astype(
            float
        )

        if np.isinf(resultado).any() or ((resultado < 0) | (resultado > 100)).any():
            raise ValueError(
                "El evaluador produjo índices fuera de [0, 100] o infinitos."
            )

        return resultado

    # =====================================================================================================
    # ANÁLISIS DE SENSIBILIDAD
    # =====================================================================================================

    def sensibilidad(
        self, configuraciones: Mapping[str, Escenario], *, referencia: str
    ) -> pd.DataFrame:
        """
        Comparar configuraciones con una referencia sobre las mismas unidades.

        Parameters
        ----------
        configuraciones : mapping
            Nombre y HiperparametrosICC, ConfiguracionIndices o función que recibe
            una copia aislada de ICC. Los hiperparámetros repiten las etapas
            registradas, excepto clustering, y devuelven su índice global.
        referencia : str
            Nombre de la configuración de referencia, incluida en el mapeo.

        Returns
        -------
        pandas.DataFrame
            Índice, ranking y diferencias por (configuración, unidad territorial).
            Una diferencia de ranking positiva indica pérdida de posiciones.
            Los empates reciben su posición promedio y las ausencias siguen NaN.
            Las diferencias de ranking se calculan sobre las unidades observadas
            en ambos escenarios. Ranking conserva la posición de cada escenario.
        """
        if len(configuraciones) < 2 or referencia not in configuraciones:
            raise ValueError("Incluya una referencia y al menos una alternativa.")

        matriz = self._obtener_matriz_evaluacion()

        resultados: dict[str, pd.Series] = {}
        for nombre, configuracion in configuraciones.items():
            if not isinstance(nombre, str) or not nombre.strip():
                raise ValueError("Cada configuración necesita un nombre no vacío.")

            if isinstance(configuracion, HiperparametrosICC):
                estudio = self.padre._recalcular_en_temporal(
                    replace(configuracion, clustering=None)
                )
                valores = estudio.indices.global_competitividad
                if valores is None:
                    raise ValueError(
                        "El escenario debe configurar el cálculo de índices."
                    )

            elif isinstance(configuracion, ConfiguracionIndices):
                valores = Indices(self.padre).calcular(configuracion, matriz=matriz)
            elif callable(configuracion):
                valores = configuracion(deepcopy(self.padre))
            else:
                raise TypeError(
                    "Cada escenario debe ser una configuración o una función."
                )

            resultados[nombre] = self._validar_indice(valores, matriz.index)

        indices = pd.DataFrame(resultados)
        comparacion = self._comparar_escenarios(indices, referencia)
        parametros = ParametrosSensibilidad(referencia=referencia)
        escenarios = deepcopy(dict(configuraciones))

        self.resultados_sensibilidad = comparacion
        self.padre.hiperparametros.sensibilidad = parametros
        self.padre.ejecucion.configuraciones_sensibilidad = escenarios
        return self.resultados_sensibilidad.copy()

    @staticmethod
    def _comparar_escenarios(indices: pd.DataFrame, referencia: str) -> pd.DataFrame:
        """Comparar índices y posiciones sobre las unidades observadas en común."""
        rankings = indices.rank(ascending=False, method="average")
        tablas: dict[str, pd.DataFrame] = {}
        for nombre in cast(list[str], indices.columns.to_list()):
            comunes = indices[nombre].notna() & indices[referencia].notna()

            # Comparamos posiciones con la misma población para aislar cambios reales
            diferencia = indices.loc[comunes, nombre].rank(
                ascending=False
            ) - indices.loc[comunes, referencia].rank(ascending=False)
            tablas[nombre] = pd.DataFrame(
                {
                    "Índice": indices[nombre],
                    "Ranking": rankings[nombre],
                    "Diferencia índice": indices[nombre] - indices[referencia],
                    "Diferencia ranking": diferencia.reindex(indices.index),
                }
            )

        return pd.concat(tablas, names=["Configuración", UNIDAD_TERRITORIAL])

    # =====================================================================================================
    # ANÁLISIS BOOTSTRAP
    # =====================================================================================================

    def bootstrapping(
        self,
        *,
        n_muestras: int = 1000,
        nivel_confianza: float = 0.95,
        semilla: int | None = 0,
        metodo_pesos: Literal["pca", "fijos"] = "pca",
        varianza_minima: float | None = None,
        tipo_tratamiento: TipoTratamientoFaltantes | None = None,
        muestras_invalidas: Literal["error", "omitir"] = "error",
        configuracion: ConfiguracionIndices | None = None,
        estimador: EstimadorBootstrap | None = None,
        hiperparametros: HiperparametrosICC | None = None,
    ) -> pd.DataFrame:
        """
        Reajustar parámetros en remuestras y evaluar las unidades originales.

        Parameters
        ----------
        n_muestras : int, default=1000
            Número de intentos de remuestreo con reemplazo, al menos dos.
        nivel_confianza : float, default=0.95
            Cobertura nominal del intervalo percentil.
        semilla : int or None, default=0
            Entero no negativo para el generador. None no fija la semilla.
        metodo_pesos : {'pca', 'fijos'}, default='pca'
            Reestimar PCA y pesos por remuestra o mantener la configuración fija.
            Con pesos fijos y normalización fija no se introduce variación.
        varianza_minima : float, optional
            Objetivo de PCA. Usa el registrado o 0.9 si todavía no se ajustó.
        tipo_tratamiento : {'exigir_completos', 'excluir_incompletos'}, optional
            Usa la política PCA registrada o exige completos. La evaluación
            conserva todas las unidades originales.
        muestras_invalidas : {'error', 'omitir'}, default='error'
            Rechazar ajustes degenerados o registrar y omitir esos intentos.
            Omitirlos condiciona la distribución a las remuestras estimables.
        configuracion : ConfiguracionIndices, optional
            Agregación base, por defecto la del último índice global calculado.
        estimador : callable, optional
            Función (remuestra, matriz_original) que reajusta parámetros y
            devuelve un índice por unidad original. Permite rehacer también
            correlación, selección u otros pasos. Reemplaza el ajuste incorporado.
        hiperparametros : HiperparametrosICC, optional
            Recalcular esas decisiones, excepto clustering, antes de remuestrear.
            El estudio principal conserva sus matrices, ajustes e índices.

        Returns
        -------
        pandas.DataFrame
            Media, desviación muestral, cuantiles ceil(B*p), rankings y conteos.
            No incluye incertidumbre individual ni de parámetros no reajustados.
            Una llamada fallida conserva los últimos resultados y parámetros válidos.
        """
        pca = (hiperparametros or self.padre.hiperparametros).pca
        if varianza_minima is None:
            varianza_minima = 0.9 if pca is None else pca["varianza_minima"]

        if tipo_tratamiento is None:
            tipo_tratamiento = (
                "exigir_completos" if pca is None else pca["tipo_tratamiento"]
            )

        return self._evaluar_bootstrap(
            {
                "n_muestras": n_muestras,
                "nivel_confianza": nivel_confianza,
                "semilla": semilla,
                "metodo_pesos": metodo_pesos,
                "varianza_minima": varianza_minima,
                "tipo_tratamiento": tipo_tratamiento,
                "muestras_invalidas": muestras_invalidas,
            },
            hiperparametros,
            configuracion,
            estimador,
        )

    def _evaluar_bootstrap(
        self,
        opciones: ParametrosBootstrap,
        hiperparametros: HiperparametrosICC | None,
        configuracion: ConfiguracionIndices | None,
        estimador: EstimadorBootstrap | None,
    ) -> pd.DataFrame:
        """Confirmar los resultados del bootstrap solo si termina sin errores."""
        if hiperparametros is None:
            temporal = AnalisisRobustez(self.padre)
        else:
            temporal = self.padre._recalcular_en_temporal(
                replace(hiperparametros, clustering=None)
            ).robustez

        resultado = temporal._ejecutar_bootstrap(
            **opciones, configuracion=configuracion, estimador=estimador
        )
        parametros = deepcopy(opciones)
        escenario = None if hiperparametros is None else hiperparametros.copiar()
        configuracion_copiada = deepcopy(configuracion)
        estimador_copiado = deepcopy(estimador)

        # Transferimos los resultados porque el estudio temporal ya no se reutiliza
        for nombre in (
            "indices_bootstrap",
            "pesos_bootstrap",
            "posiciones_remuestreo",
            "componentes_bootstrap",
            "fallos_bootstrap",
            "resumen_bootstrap",
            "unidades_ajuste",
            "parametros_bootstrap",
        ):
            setattr(self, nombre, getattr(temporal, nombre))

        self.padre.hiperparametros.bootstrap = parametros
        self.padre.ejecucion.escenario_bootstrap = escenario
        self.padre.ejecucion.configuracion_bootstrap = configuracion_copiada
        self.padre.ejecucion.estimador_bootstrap = estimador_copiado
        return resultado

    def _ejecutar_bootstrap(
        self,
        *,
        n_muestras: int,
        nivel_confianza: float,
        semilla: int | None,
        metodo_pesos: Literal["pca", "fijos"],
        varianza_minima: float,
        tipo_tratamiento: TipoTratamientoFaltantes,
        muestras_invalidas: Literal["error", "omitir"],
        configuracion: ConfiguracionIndices | None,
        estimador: EstimadorBootstrap | None,
    ) -> pd.DataFrame:
        """Calcular el bootstrap y preparar sus resultados sin confirmar el estado principal."""
        self._validar_bootstrap(
            n_muestras, nivel_confianza, metodo_pesos, muestras_invalidas, semilla
        )

        if not np.isfinite(varianza_minima) or not 0 <= varianza_minima <= 1:
            raise ValueError("varianza_minima debe estar entre cero y uno.")

        original = self._obtener_matriz_evaluacion()
        ajuste = _preprocesamiento.tratar_faltantes(original, tipo_tratamiento)
        decisiones = configuracion or self.padre.indices.configuracion
        if estimador is None and decisiones is None:
            raise RuntimeError(
                "Defina la configuración de índices antes del bootstrap."
            )

        self._preparar_remuestreo(ajuste, n_muestras, semilla)
        self._remuestrear(
            ajuste,
            original,
            decisiones,
            estimador,
            metodo_pesos,
            varianza_minima,
            muestras_invalidas,
        )
        self.parametros_bootstrap = {
            "intentos": n_muestras,
            "validas": self.indices_bootstrap.shape[1],
            "nivel_confianza": nivel_confianza,
            "semilla": semilla,
            "metodo_pesos": "personalizado" if estimador is not None else metodo_pesos,
            "varianza_minima": varianza_minima,
            "tipo_tratamiento": tipo_tratamiento,
            "muestras_invalidas": muestras_invalidas,
        }

        resultado = self._resumir_bootstrap(nivel_confianza)
        return resultado

    def _preparar_remuestreo(
        self, ajuste: pd.DataFrame, cantidad: int, semilla: int | None
    ) -> None:
        """Generar posiciones de remuestreo y registrar las unidades de ajuste."""
        self._limpiar_bootstrap()

        generador = np.random.default_rng(semilla)
        posiciones = generador.integers(0, len(ajuste), size=(cantidad, len(ajuste)))

        self.posiciones_remuestreo = pd.DataFrame(
            posiciones.T, columns=range(1, cantidad + 1)
        )
        self.unidades_ajuste = tuple(ajuste.index)

    def _resumir_bootstrap(self, nivel_confianza: float) -> pd.DataFrame:
        """Calcular rankings y resúmenes de los índices remuestreados."""
        self.resumen_bootstrap = pd.concat(
            [
                self._resumir(self.indices_bootstrap, nivel_confianza),
                self._resumir(self.rankings_bootstrap, nivel_confianza).add_prefix(
                    "Ranking "
                ),
            ],
            axis=1,
        )
        return self.resumen_bootstrap.copy()

    def _remuestrear(
        self,
        ajuste: pd.DataFrame,
        original: pd.DataFrame,
        configuracion: ConfiguracionIndices | None,
        estimador: EstimadorBootstrap | None,
        metodo: Literal["pca", "fijos"],
        varianza: float,
        invalidas: Literal["error", "omitir"],
    ) -> None:
        """Calcular índices para cada remuestra y registrar fallos de ajuste."""
        resultados: dict[int, pd.Series] = {}
        pesos: dict[int, pd.Series] = {}
        cantidades: dict[int, int] = {}
        fallos: list[dict[str, object]] = []

        for etiqueta, posiciones in self.posiciones_remuestreo.items():
            iteracion = cast(int, etiqueta)
            muestra = ajuste.iloc[posiciones.to_numpy(dtype=int)].reset_index(drop=True)
            try:
                if estimador is not None:
                    valores = estimador(muestra.copy(), original.copy())
                else:
                    if configuracion is None:
                        raise RuntimeError("No se definió la configuración de índices.")

                    valores, pesos_iteracion, cantidad = self._ajustar_indices(
                        muestra, original, configuracion, metodo, varianza
                    )
                    pesos[iteracion], cantidades[iteracion] = pesos_iteracion, cantidad

                resultados[iteracion] = self._validar_indice(valores, original.index)

            except (ValueError, np.linalg.LinAlgError) as error:
                if invalidas == "error":
                    raise ValueError(
                        f"Remuestra {iteracion} no estimable: {error}"
                    ) from error

                pesos.pop(iteracion, None)
                cantidades.pop(iteracion, None)
                fallos.append({"Iteración": iteracion, "Motivo": str(error)})

        self.indices_bootstrap = pd.DataFrame(resultados, index=original.index)
        self.pesos_bootstrap = pd.DataFrame(pesos)
        self.componentes_bootstrap = pd.Series(
            cantidades, dtype=int, name="Componentes retenidas"
        )
        self.fallos_bootstrap = pd.DataFrame(fallos, columns=["Iteración", "Motivo"])

        if len(resultados) < 2:
            raise ValueError(
                "Se requieren al menos dos remuestras estimables. "
                f"Se obtuvieron {len(resultados)} de {len(self.posiciones_remuestreo.columns)}."
            )

    def _ajustar_indices(
        self,
        muestra: pd.DataFrame,
        original: pd.DataFrame,
        configuracion: ConfiguracionIndices,
        metodo: Literal["pca", "fijos"],
        varianza: float,
    ) -> tuple[pd.Series, pd.Series, int]:
        """Ajustar los pesos indicados y evaluar el índice en las unidades originales."""
        cantidad = 0

        if metodo == "pca":
            pca = PCA(self.padre)
            componentes = pca.construir_pca(matriz=muestra, varianza_minima=varianza)
            configuracion = replace(
                configuracion,
                pesos_variables={
                    Variable.desde_tupla(clave): float(peso)
                    for clave, peso in pca.obtener_pesos().items()
                },
            )
            cantidad = componentes.shape[1]

        indices = Indices(self.padre)
        resultado = indices.calcular(configuracion, matriz=original)

        return resultado, indices.pesos_variables.copy(), cantidad

    @staticmethod
    def _validar_bootstrap(
        cantidad: int,
        confianza: float,
        metodo: str,
        invalidas: str,
        semilla: int | None,
    ) -> None:
        """Comprobar que los parámetros del bootstrap estén dentro de rango."""
        if isinstance(cantidad, bool) or not isinstance(cantidad, int) or cantidad < 2:
            raise ValueError("n_muestras debe ser un entero mayor o igual a dos.")

        if not np.isfinite(confianza) or not 0 < confianza < 1:
            raise ValueError(
                "nivel_confianza debe estar estrictamente entre cero y uno."
            )

        if metodo not in ("pca", "fijos") or invalidas not in ("error", "omitir"):
            raise ValueError("Método de ponderación o política de remuestras inválido.")

        if semilla is not None and (
            isinstance(semilla, bool) or not isinstance(semilla, int) or semilla < 0
        ):
            raise ValueError("semilla debe ser None o un entero no negativo.")

    @staticmethod
    def _resumir(muestras: pd.DataFrame, confianza: float) -> pd.DataFrame:
        """Resumir índices por unidad con dispersión y límites de confianza."""
        inferior = pd.Series(np.nan, index=muestras.index)
        superior = inferior.copy()
        probabilidades = [(1 - confianza) / 2, (1 + confianza) / 2]

        for unidad, valores in muestras.iterrows():
            observados = valores.dropna().to_numpy(dtype=float)
            if len(observados) >= 2:
                inferior.at[unidad], superior.at[unidad] = np.quantile(
                    observados, probabilidades, method="inverted_cdf"
                )

        return pd.DataFrame(
            {
                "Media": muestras.mean(axis=1),
                "Desviación estándar": muestras.std(axis=1, ddof=1),
                "Inferior": inferior,
                "Superior": superior,
                "Muestras válidas": muestras.notna().sum(axis=1),
            }
        )
