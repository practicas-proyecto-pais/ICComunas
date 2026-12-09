"""Agregación jerárquica de variables, fuentes, categorías y subsistemas."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd

from . import _preprocesamiento
from ._configuracion_indices import ConfiguracionIndices
from ._constantes import NIVELES_CATEGORIA
from ._tipos import (
    Categoria,
    CategoriaPorFuente,
    TipoTratamientoFaltantesIndices,
    Variable,
)

if TYPE_CHECKING:
    from .icc import ICC


def normalizar_pesos[Clave: Hashable](
    claves: Sequence[Clave], pesos: Mapping[Clave, float] | None = None
) -> dict[Clave, float]:
    """
    Normalizar pesos relativos sobre un conjunto exacto de claves.

    Parameters
    ----------
    claves : sequence
        Identificadores del grupo que se desea agregar.
    pesos : mapping, optional
        Pesos finitos no negativos para todas las claves, por defecto uniformes.

    Returns
    -------
    dict
        Pesos cuya suma es uno.
    """
    if not claves:
        raise ValueError("No se puede ponderar un grupo vacío.")

    if pesos is not None and set(pesos) != set(claves):
        raise ValueError(
            "Los pesos deben identificar exactamente los elementos del grupo."
        )

    valores = np.array(
        [1.0 if pesos is None else pesos[clave] for clave in claves], dtype=float
    )
    if not np.isfinite(valores).all() or (valores < 0).any() or valores.max() <= 0:
        raise ValueError(
            "Los pesos deben ser finitos, no negativos y sumar un valor positivo."
        )

    valores = valores / valores.max()
    valores /= valores.sum()

    return {clave: float(valor) for clave, valor in zip(claves, valores, strict=True)}


def promedio_ponderado(
    datos: pd.DataFrame, pesos: pd.Series, faltantes: TipoTratamientoFaltantesIndices
) -> tuple[pd.Series, pd.Series]:
    """
    Agregar columnas y registrar la fracción de peso observada por fila.

    Parameters
    ----------
    datos : pandas.DataFrame
        Valores a agregar.
    pesos : pandas.Series
        Pesos normalizados con identificadores iguales a las columnas.
    faltantes : {'propagar', 'error'}
        Mantener el índice ausente o rechazar el cálculo si faltan datos con
        peso positivo.

    Returns
    -------
    tuple
        Puntaje agregado y proporción del peso con observaciones.
    """
    if faltantes not in ("propagar", "error"):
        raise ValueError("faltantes debe ser 'propagar' o 'error'.")

    activos = pesos.loc[pesos > 0]
    valores = datos.loc[:, activos.index]
    cobertura = valores.notna().mul(activos, axis=1).sum(axis=1)

    if faltantes == "error" and valores.isna().any().any():
        raise ValueError("Hay datos no observados con ponderación positiva.")

    contribuciones = valores.mul(activos, axis=1)
    resultado = contribuciones.sum(axis=1, skipna=False)

    return resultado.clip(0, 100), cobertura.clip(0, 1)


class Indices:
    """
    Construir índices con pesos no negativos y decisiones explícitas.

    Parameters
    ----------
    padre : ICC
        Instancia del estudio.

    Attributes
    ----------
    por_fuente, por_categoria, por_subsistema : pandas.DataFrame or None
        Índices intermedios, con la misma unidad territorial en las filas.
    global_competitividad, ranking : pandas.Series or None
        Puntaje global y posición descendente, promediando posiciones empatadas.
    configuracion : ConfiguracionIndices or None
        Categorías y pesos efectivos del último índice global calculado.
    """

    # Estudio compartido con las demás etapas
    padre: ICC

    por_fuente: pd.DataFrame | None
    por_categoria: pd.DataFrame | None
    por_subsistema: pd.DataFrame | None

    # Resultado y configuración efectiva que consume el análisis de robustez
    global_competitividad: pd.Series | None
    configuracion: ConfiguracionIndices | None
    pesos_variables: pd.Series

    # Coberturas públicas para interpretar la información disponible en cada nivel
    cobertura_por_fuente: pd.DataFrame
    cobertura_por_categoria: pd.DataFrame
    cobertura_por_subsistema: pd.DataFrame
    cobertura_global: pd.Series

    # Parámetros efectivos públicos para continuar la agregación y reproducirla
    categorias_variables: dict[Variable, str]
    alpha: pd.Series
    pesos_categorias: pd.Series
    pesos_subsistemas: pd.Series
    faltantes: TipoTratamientoFaltantesIndices

    def __init__(self, padre: ICC) -> None:
        """Inicializar el agregador de índices vinculado al estudio."""
        self.padre = padre
        self._restablecer_resultados()

    def _invalidar_resultados_robustez(self) -> None:
        """Invalidar los resultados posteriores al cambiar los índices."""
        if self is self.padre.indices:
            self.padre._restablecer_desde("indices")

    def _restablecer_global(self) -> None:
        """Restablecer el índice global, su ranking y la configuración efectiva."""
        self.global_competitividad = None
        self.configuracion = None
        self.pesos_subsistemas = pd.Series(dtype=float)
        self.cobertura_global = pd.Series(dtype=float)

    def _restablecer_resultados(self) -> None:
        """Restablecer índices intermedios, pesos, coberturas y ranking."""
        self.por_fuente = None
        self.por_categoria = None
        self.por_subsistema = None
        self._restablecer_global()

        self.categorias_variables = {}
        self.faltantes = "propagar"
        self.pesos_variables = pd.Series(dtype=float)
        self.alpha = pd.Series(dtype=float)
        self.pesos_categorias = pd.Series(dtype=float)
        self.pesos_subsistemas = pd.Series(dtype=float)

        self.cobertura_por_fuente = pd.DataFrame()
        self.cobertura_por_categoria = pd.DataFrame()
        self.cobertura_por_subsistema = pd.DataFrame()
        self.cobertura_global = pd.Series(dtype=float)

    @property
    def ranking(self) -> pd.Series | None:
        """
        Obtener la posición descendente del índice global vigente.

        Returns
        -------
        pandas.Series or None
            Posiciones desde uno, con promedio para empates. None si aún no
            se calcula el índice global.
        """
        if self.global_competitividad is None:
            return None

        return self.global_competitividad.rank(
            ascending=False, method="average"
        ).rename("Ranking")

    # =====================================================================================================
    # ÍNDICES POR CATEGORÍA
    # =====================================================================================================

    def indice_categoria(
        self,
        categorias: Mapping[Variable, str] | None = None,
        *,
        pesos_variables: Mapping[Variable, float] | None = None,
        alpha: float | Mapping[Categoria, float] = 0.5,
        faltantes: TipoTratamientoFaltantesIndices = "propagar",
        matriz: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Agregar variables por fuente y combinar fuentes dentro de cada categoría.

        Parameters
        ----------
        categorias : mapping, optional
            Categorías alternativas. Sin mapeo se consulta el nivel Categoría.
            Si falta alguna asignación se rechaza el cálculo. Puede incluir las
            variables excluidas por normalización para conservar sus categorías.
        pesos_variables : mapping, optional
            Pesos relativos de todas las variables, uniformes por defecto.
            Se normalizan dentro de cada categoría y fuente.
        alpha : float or mapping, default=0.5
            Peso externo por (subsistema, categoría), entre cero y uno.
            I = alpha * I_externa + (1 - alpha) * I_encuesta. Con una sola
            fuente se utiliza su índice con peso uno.
        faltantes : {'propagar', 'error'}, default='propagar'
            Mantener el índice ausente o rechazar el cálculo si faltan datos con
            peso positivo en el nivel solicitado.
        matriz : pandas.DataFrame, optional
            Puntajes de evaluación, por defecto, selección o matriz normalizada.

        Returns
        -------
        pandas.DataFrame
            Índices por (subsistema, categoría) en [0, 100], o NaN.
        """
        datos = _preprocesamiento.obtener_matriz(self.padre, matriz)
        asignaciones = self._resolver_categorias(datos, categorias)

        variables = {Variable.desde_tupla(clave) for clave in datos.columns}
        if pesos_variables is not None and set(pesos_variables) != variables:
            raise ValueError("Se requiere un peso para cada variable seleccionada.")

        indices_por_clave, cobertura_por_clave, pesos_por_variable = (
            self._agregar_fuentes(datos, asignaciones, pesos_variables, faltantes)
        )
        indices_por_categoria, cobertura_por_categorias, alphas = (
            self._combinar_fuentes(indices_por_clave, alpha, faltantes)
        )

        self.por_fuente, self.por_categoria = indices_por_clave, indices_por_categoria
        self.cobertura_por_fuente, self.cobertura_por_categoria = (
            cobertura_por_clave,
            cobertura_por_categorias,
        )
        self.pesos_variables, self.alpha = pesos_por_variable, alphas
        self.categorias_variables = asignaciones
        self.faltantes = faltantes

        # Limpiamos los datos dependientes del índice de categorías
        self.por_subsistema = None
        self.pesos_categorias = pd.Series(dtype=float)
        self.cobertura_por_subsistema = pd.DataFrame()
        self._restablecer_global()
        self._invalidar_resultados_robustez()

        if self is self.padre.indices:
            self.padre._sincronizar_seleccion(matriz)
            self.padre.hiperparametros.indices = deepcopy(
                ConfiguracionIndices(
                    categorias=categorias,
                    pesos_variables=pesos_variables,
                    alpha=alpha,
                    faltantes=faltantes,
                )
            )
            self.padre.ejecucion.matriz_indices = deepcopy(matriz)
            self.padre.hiperparametros.metodo_pesos_indices = "fijos"
            self.padre.ejecucion.nivel_indices = "categoria"

        return indices_por_categoria.copy()

    def _resolver_categorias(
        self, datos: pd.DataFrame, categorias: Mapping[Variable, str] | None
    ) -> dict[Variable, str]:
        """Resolver y validar la categoría conceptual de cada variable."""
        variables = [Variable.desde_tupla(clave) for clave in datos.columns]
        excluidas = self._identificar_variables_excluidas_normalizacion(datos)

        if categorias is None:
            categorias = {
                variable: variable.categoria
                for variable in [*variables, *excluidas]
                if isinstance(variable.categoria, str) and variable.categoria.strip()
            }

        obligatorias = set(variables)
        permitidas = obligatorias | set(excluidas)

        # Las categorías deben identificar las variables seleccionadas, solo se
        # admiten además variables excluidas por la normalización del estudio
        if obligatorias - set(categorias) or set(categorias) - permitidas:
            raise ValueError(
                "Complete Categoría en las fuentes o declare `categorias` explícitamente."
            )

        asignaciones: dict[Variable, str] = {}
        for variable in [
            *variables,
            *(variable for variable in excluidas if variable in categorias),
        ]:  # Iteramos sobre todas las variables válidas
            categoria = categorias[variable]
            if not isinstance(categoria, str) or not categoria.strip():
                raise ValueError(f"Categoría no definida para {variable}.")

            if variable.fuente not in ("Externa", "Encuesta"):
                raise ValueError(f"Fuente desconocida: {variable.fuente}.")

            asignaciones[variable] = categoria.strip()

        return asignaciones

    def _identificar_variables_excluidas_normalizacion(
        self, datos: pd.DataFrame
    ) -> tuple[Variable, ...]:
        """Identificar pérdidas por normalización dentro del universo analizado."""
        completa = self.padre.matriz.matriz_completa
        normalizada = self.padre.matriz.matriz_completa_normalizada
        seleccionada = self.padre.reduccion.matriz_seleccionada
        base = normalizada if seleccionada is None else seleccionada

        # Una matriz alternativa con otras variables define su propio universo
        if completa is None or normalizada is None or base is None:
            return ()

        if set(datos.columns) != set(base.columns):
            return ()

        return tuple(
            Variable.desde_tupla(clave)
            for clave in completa.columns
            if clave not in normalizada.columns
        )

    @staticmethod
    def _agregar_fuentes(
        datos: pd.DataFrame,
        categorias: Mapping[Variable, str],
        relativos: Mapping[Variable, float] | None,
        faltantes: TipoTratamientoFaltantesIndices,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """Agregar variables por fuente y calcular sus coberturas y pesos."""
        variables_por_clave: dict[CategoriaPorFuente, list[Variable]] = {}
        for variable, categoria in categorias.items():
            clave = (variable.subsistema, categoria, variable.fuente)
            variables_por_clave.setdefault(clave, []).append(variable)

        resultados_por_clave: dict[CategoriaPorFuente, pd.Series] = {}
        coberturas_por_clave: dict[CategoriaPorFuente, pd.Series] = {}
        pesos_efectivos: dict[Variable, float] = {}

        for clave, variables in variables_por_clave.items():
            presentes = [
                variable
                for variable in variables
                if variable.como_tupla() in datos.columns
            ]
            if not presentes:
                # Mantener la pérdida conceptual aunque no queden puntajes agregables
                resultados_por_clave[clave] = pd.Series(np.nan, index=datos.index)
                coberturas_por_clave[clave] = pd.Series(0.0, index=datos.index)
                continue

            pesos_grupo = (
                None
                if relativos is None
                else {variable: relativos[variable] for variable in presentes}
            )
            pesos = normalizar_pesos(presentes, pesos_grupo)
            pesos_efectivos.update(pesos)

            # Una fuente sin peso en la combinación no exige observaciones
            tratamiento = "propagar" if faltantes == "error" else faltantes

            datos_por_clave = datos.loc[
                :, [variable.como_tupla() for variable in presentes]
            ]
            serie_pesos = pd.Series(
                {variable.como_tupla(): peso for variable, peso in pesos.items()}
            )

            resultados_por_clave[clave], coberturas_por_clave[clave] = (
                promedio_ponderado(datos_por_clave, serie_pesos, tratamiento)
            )

        indices_por_clave, cobertura_por_clave = (
            pd.DataFrame(resultados_por_clave),
            pd.DataFrame(coberturas_por_clave),
        )
        indices_por_clave.columns.names = [*NIVELES_CATEGORIA, "Fuente"]
        cobertura_por_clave.columns = indices_por_clave.columns

        pesos_variables = pd.Series(
            {variable.como_tupla(): peso for variable, peso in pesos_efectivos.items()},
            name="Peso variable",
            dtype=float,
        ).reindex(datos.columns)

        return indices_por_clave, cobertura_por_clave, pesos_variables

    @staticmethod
    def _combinar_fuentes(
        fuentes: pd.DataFrame,
        alpha: float | Mapping[Categoria, float],
        faltantes: TipoTratamientoFaltantesIndices,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """Combinar fuentes por categoría aplicando sus valores de alpha."""
        categorias = list(
            dict.fromkeys((clave[0], clave[1]) for clave in fuentes.columns)
        )

        if isinstance(alpha, Mapping) and set(alpha) - set(categorias):
            raise ValueError("alpha contiene categorías desconocidas.")

        if isinstance(alpha, Mapping) and any(
            not np.isfinite(valor) or not 0 <= valor <= 1 for valor in alpha.values()
        ):
            raise ValueError("Todos los valores de alpha deben estar entre cero y uno.")

        if not isinstance(alpha, Mapping) and (
            not np.isfinite(alpha) or not 0 <= alpha <= 1
        ):
            raise ValueError("alpha debe estar entre cero y uno.")

        indices_categorias: dict[Categoria, pd.Series] = {}
        coberturas_categorias: dict[Categoria, pd.Series] = {}
        alphas: dict[Categoria, float] = {}
        for categoria in categorias:
            datos = cast(
                pd.DataFrame,
                fuentes.xs(categoria, axis=1, level=tuple(NIVELES_CATEGORIA)),
            )

            if len(datos.columns) == 1:
                alpha_particular = 1.0 if datos.columns[0] == "Externa" else 0.0
                pesos = pd.Series({datos.columns[0]: 1.0})
            else:
                if isinstance(alpha, Mapping) and categoria not in alpha:
                    raise ValueError(f"Falta alpha para {categoria}.")

                alpha_particular = float(
                    alpha[categoria] if isinstance(alpha, Mapping) else alpha
                )
                if not np.isfinite(alpha_particular) or not 0 <= alpha_particular <= 1:
                    raise ValueError(f"alpha inválido para {categoria}.")

                pesos = pd.Series(
                    {"Externa": alpha_particular, "Encuesta": 1.0 - alpha_particular}
                )

            alphas[categoria] = alpha_particular
            indices_categorias[categoria], coberturas_categorias[categoria] = (
                promedio_ponderado(datos, pesos, faltantes)
            )

        indices, cobertura = (
            pd.DataFrame(indices_categorias),
            pd.DataFrame(coberturas_categorias),
        )
        indices.columns.names = NIVELES_CATEGORIA
        cobertura.columns = indices.columns

        return indices, cobertura, pd.Series(alphas, name="Alpha")

    # =====================================================================================================
    # ÍNDICES POR SUBSISTEMA
    # =====================================================================================================

    def indice_subsistema(
        self, pesos_categorias: Mapping[Categoria, float] | None = None
    ) -> pd.DataFrame:
        """
        Agregar las categorías de cada subsistema.

        Parameters
        ----------
        pesos_categorias : mapping, optional
            Pesos relativos de todas las categorías. Por defecto uniformes
            dentro de cada subsistema, sin asumir un número fijo de categorías.

        Returns
        -------
        pandas.DataFrame
            Puntajes de los subsistemas y coberturas en el atributo correspondiente.
        """
        if self.por_categoria is None:
            raise RuntimeError("Primero calcule los índices por categoría.")

        if pesos_categorias is not None and set(pesos_categorias) != set(
            self.por_categoria.columns
        ):
            raise ValueError("Se requiere un peso para cada categoría.")

        resultados_subsistema: dict[str, pd.Series] = {}
        coberturas_subsistema: dict[str, pd.Series] = {}
        efectivos: dict[Categoria, float] = {}
        categorias = cast(list[Categoria], self.por_categoria.columns.to_list())

        for subsistema in self.por_categoria.columns.get_level_values(
            "Subsistema"
        ).unique():
            claves = [clave for clave in categorias if clave[0] == subsistema]
            relativos = (
                None
                if pesos_categorias is None
                else {clave: pesos_categorias[clave] for clave in claves}
            )

            pesos = normalizar_pesos(claves, relativos)
            efectivos.update(pesos)
            resultados_subsistema[subsistema], coberturas_subsistema[subsistema] = (
                promedio_ponderado(
                    self.por_categoria.loc[:, claves], pd.Series(pesos), self.faltantes
                )
            )

        self.por_subsistema = pd.DataFrame(resultados_subsistema)
        self.por_subsistema.columns.name = "Subsistema"
        self.cobertura_por_subsistema = pd.DataFrame(coberturas_subsistema)
        self.pesos_categorias = pd.Series(efectivos, name="Peso categoría")
        self.pesos_categorias.index.names = NIVELES_CATEGORIA
        self._restablecer_global()
        self._invalidar_resultados_robustez()

        if self is self.padre.indices:
            self.padre.hiperparametros.indices = replace(
                self.padre.hiperparametros.indices or ConfiguracionIndices(),
                pesos_categorias=deepcopy(pesos_categorias),
                pesos_subsistemas=None,
            )
            self.padre.ejecucion.nivel_indices = "subsistema"

        return self.por_subsistema.copy()

    # =====================================================================================================
    # ÍNDICES COMPLETOS
    # =====================================================================================================

    def indice_global(
        self, pesos_subsistemas: Mapping[str, float] | None = None
    ) -> pd.Series:
        """
        Agregar subsistemas y registrar el ranking y la configuración efectiva.

        Parameters
        ----------
        pesos_subsistemas : mapping, optional
            Pesos relativos de todos los subsistemas, uniformes por defecto.

        Returns
        -------
        pandas.Series
            Índice global en [0, 100]. Los índices no observados conservan NaN.
        """
        if self.por_subsistema is None:
            raise RuntimeError("Primero calcule los índices por subsistema.")

        pesos = normalizar_pesos(list(self.por_subsistema.columns), pesos_subsistemas)
        serie_pesos = pd.Series(pesos, name="Peso subsistema")
        resultado, cobertura = promedio_ponderado(
            self.por_subsistema, serie_pesos, self.faltantes
        )

        self.pesos_subsistemas = serie_pesos
        self.cobertura_global = cobertura
        self.global_competitividad = resultado.rename("ICC")

        self.configuracion = ConfiguracionIndices(
            categorias=self.categorias_variables.copy(),
            pesos_variables={
                Variable.desde_tupla(clave): float(peso)
                for clave, peso in self.pesos_variables.items()
            },
            alpha=cast(dict[Categoria, float], self.alpha.to_dict()),
            pesos_categorias=cast(
                dict[Categoria, float], self.pesos_categorias.to_dict()
            ),
            pesos_subsistemas=pesos,
            faltantes=self.faltantes,
        )
        self._invalidar_resultados_robustez()

        if self is self.padre.indices:
            self.padre.hiperparametros.indices = replace(
                self.padre.hiperparametros.indices or ConfiguracionIndices(),
                pesos_subsistemas=deepcopy(pesos_subsistemas),
            )
            self.padre.ejecucion.nivel_indices = "global"

        return self.global_competitividad.copy()

    def _resolver_configuracion_pesos(
        self,
        configuracion: ConfiguracionIndices | None,
        metodo_pesos: Literal["fijos", "pca"],
    ) -> ConfiguracionIndices:
        """Obtener los pesos efectivos sin modificar las decisiones solicitadas."""
        if metodo_pesos not in ("fijos", "pca"):
            raise ValueError("metodo_pesos debe ser 'fijos' o 'pca'.")

        decisiones = configuracion or ConfiguracionIndices()
        if metodo_pesos == "pca":
            decisiones = replace(
                decisiones,
                pesos_variables={
                    Variable.desde_tupla(clave): float(peso)
                    for clave, peso in self.padre.pca.obtener_pesos().items()
                },
            )

        return decisiones

    def calcular(
        self,
        configuracion: ConfiguracionIndices | None = None,
        *,
        matriz: pd.DataFrame | None = None,
        metodo_pesos: Literal["fijos", "pca"] = "fijos",
    ) -> pd.Series:
        """
        Ejecutar los tres niveles de cálculo de índices con una configuración dada.

        Parameters
        ----------
        configuracion : ConfiguracionIndices, optional
            Decisiones de agregación. Por defecto consulta categorías en
            metadatos, usa pesos uniformes y propaga las ausencias.
        matriz : pandas.DataFrame, optional
            Puntajes alternativos con identificadores de variables completos.
        metodo_pesos : {'fijos', 'pca'}, default='fijos'
            Usar los pesos declarados u obtenerlos del PCA vigente.

        Returns
        -------
        pandas.Series
            Índice global. Los resultados intermedios permanecen accesibles.
        """
        decisiones = self._resolver_configuracion_pesos(configuracion, metodo_pesos)

        # Validar ausencias al conocer los pesos efectivos de toda la jerarquía
        tratamiento = (
            "propagar" if decisiones.faltantes == "error" else decisiones.faltantes
        )

        # Creamos una nueva instancia para no sobreescribir el último análisis válido
        # en caso de que ocurra una solicitud fallida en algún paso
        estudio = Indices(self.padre)
        estudio.indice_categoria(
            decisiones.categorias,
            pesos_variables=decisiones.pesos_variables,
            alpha=decisiones.alpha,
            faltantes=tratamiento,
            matriz=matriz,
        )

        estudio.indice_subsistema(decisiones.pesos_categorias)
        estudio.faltantes = decisiones.faltantes

        resultado = estudio.indice_global(decisiones.pesos_subsistemas)

        # Sobreescribimos los atributos actuales con los de la instancia exitosa
        self.__dict__.update(estudio.__dict__)

        if self is self.padre.indices:
            self._invalidar_resultados_robustez()
            self.padre._sincronizar_seleccion(matriz)
            self.padre.hiperparametros.indices = deepcopy(
                configuracion or ConfiguracionIndices()
            )
            self.padre.ejecucion.matriz_indices = deepcopy(matriz)
            self.padre.hiperparametros.metodo_pesos_indices = metodo_pesos
            self.padre.ejecucion.nivel_indices = "global"

        return resultado
