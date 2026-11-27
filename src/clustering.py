"""Tipologías comunales mediante clustering jerárquico de características numéricas."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import NDArray
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import _preprocesamiento
from ._constantes import NIVELES_VARIABLE
from ._tipos import TipoTratamientoFaltantes
from .hiperparametros import ParametrosClustering

if TYPE_CHECKING:
    from .icc import ICC


class Clustering:
    """
    Agrupar comunas por semejanza de sus características, sin restricciones espaciales.

    Parameters
    ----------
    padre : ICC
        Estudio que contiene los indicadores normalizados y los metadatos comunales.

    Attributes
    ----------
    grupos : pandas.Series or None
        Grupo por unidad utilizada, numerado desde uno. Las excluidas no se etiquetan.
    enlaces : pandas.DataFrame
        Hijos, distancia y cantidad de unidades de cada fusión, para un dendrograma.
        Las hojas corresponden al orden de grupos.index.
    perfiles : pandas.DataFrame
        Promedios por grupo de los indicadores normalizados y los atributos comunales,
        antes de estandarizarlos.
    silhouette : float or None
        Calidad de la partición. NaN con un grupo o un grupo por unidad.
    variables_constantes, unidades_excluidas : tuple
        Características sin variación y unidades omitidas por sus ausencias.
    """

    MAXIMO_CANDIDATOS: ClassVar[int] = 10
    INICIALES_A_EXCLUIR: ClassVar[tuple[str, ...]] = ("codigo", "cut", "id_", "id ")
    METADATO_A_EXCLUIR: ClassVar[tuple[str, ...]] = (
        "id",
        "region",
        "región",
        "provincia",
        "comuna",
        "nombre",
    )

    # Estudio compartido con las demás etapas
    padre: ICC

    # Resultados públicos para interpretar la partición y su jerarquía
    grupos: pd.Series | None
    enlaces: pd.DataFrame
    perfiles: pd.DataFrame
    silhouette: float | None

    # Exclusiones que condicionan la interpretación del ajuste
    variables_constantes: tuple[Hashable, ...]
    unidades_excluidas: tuple[Hashable, ...]

    def __init__(self, padre: ICC) -> None:
        """Inicializar los resultados del clustering vinculado al estudio."""
        self.padre = padre
        self._restablecer_resultados()

    def _restablecer_resultados(self) -> None:
        """Retirar los resultados de un ajuste que dejó de estar vigente."""
        self.grupos = None
        self.enlaces = pd.DataFrame()
        self.perfiles = pd.DataFrame()
        self.silhouette = None
        self.variables_constantes = ()
        self.unidades_excluidas = ()

    # =====================================================================================================
    # CLUSTERING JERÁRQUICO
    # =====================================================================================================

    def clustering_jerarquico(
        self,
        n_grupos: int,
        *,
        enlace: Literal["ward", "complete", "average", "single"] = "ward",
        distancia: Literal["euclidean", "manhattan", "cosine"] = "euclidean",
        usar_datos_comunas: bool = True,
        tipo_tratamiento: TipoTratamientoFaltantes = "exigir_completos",
    ) -> pd.Series:
        """
        Agrupar unidades territoriales según sus características estandarizadas.

        Parameters
        ----------
        n_grupos : int
            Número de grupos, entre uno y la cantidad de unidades completas.
        enlace : {'ward', 'complete', 'average', 'single'}, default='ward'
            Criterio de fusión. Ward requiere distancia euclidiana.
        distancia : {'euclidean', 'manhattan', 'cosine'}, default='euclidean'
            Distancia entre las características estandarizadas.
        usar_datos_comunas : bool, default=True
            Añadir atributos cuantitativos del JSON comunal, conservando ausencias.
            No incluir etiquetas, booleanos ni códigos identificadores.
        tipo_tratamiento : {'exigir_completos', 'excluir_incompletos'}, default='exigir_completos'
            Rechazar ausencias o excluir sus filas, sin imputar ni asignarles grupos.

        Returns
        -------
        pandas.Series
            Grupos de las unidades utilizadas. Los perfiles conservan los puntajes
            y la escala de los atributos comunales, incluidas las constantes omitidas.
        """
        originales = self._obtener_caracteristicas(usar_datos_comunas)
        datos = _preprocesamiento.tratar_faltantes(originales, tipo_tratamiento)
        self._validar_jerarquia(n_grupos, len(datos), enlace, distancia)

        estandarizada, constantes = self._estandarizar(datos)
        grupos, enlaces = self._calcular_jerarquia(
            estandarizada, n_grupos, enlace, distancia
        )

        perfiles = datos.groupby(grupos, sort=True).mean()
        silhouette = self._silhouette(estandarizada, grupos, distancia)

        parametros = ParametrosClustering(
            n_grupos=n_grupos,
            enlace=enlace,
            distancia=distancia,
            usar_datos_comunas=usar_datos_comunas,
            tipo_tratamiento=tipo_tratamiento,
        )

        # Confirmamos el ajuste y sus entradas cuando todos los resultados son válidos
        self.grupos, self.enlaces, self.perfiles = grupos, enlaces, perfiles
        self.silhouette = silhouette
        self.variables_constantes = constantes
        self.unidades_excluidas = tuple(
            originales.index.difference(datos.index, sort=False)
        )

        if self is self.padre.clustering:
            self.padre._sincronizar_seleccion(None)
            self.padre.hiperparametros.clustering = parametros

        return grupos.copy()

    def _obtener_caracteristicas(self, usar_datos_comunas: bool) -> pd.DataFrame:
        """Preparar características para clústering, usando la matriz de datos y datos generales las comunas."""
        if not isinstance(usar_datos_comunas, bool):
            raise TypeError("usar_datos_comunas debe ser un booleano.")

        datos = _preprocesamiento.obtener_matriz(self.padre)

        if not usar_datos_comunas:
            return datos

        datos = self._agregar_datos_territoriales(datos)

        return _preprocesamiento.preparar_matriz(datos, permitir_nan=True)

    def _agregar_datos_territoriales(self, datos: pd.DataFrame) -> pd.DataFrame:
        """Alinear los atributos territoriales con las unidades de la matriz de entrada."""
        metadatos = pd.DataFrame.from_dict(
            self.padre.datos_comunas, orient="index"
        ).reindex(datos.index)

        adicionales: dict[tuple[Hashable, ...], pd.Series] = {}

        for nombre in metadatos:
            normalizado = str(nombre).casefold().replace("ó", "o")

            if (normalizado in self.METADATO_A_EXCLUIR) or (
                normalizado.startswith(self.INICIALES_A_EXCLUIR)
            ):
                continue

            observados = metadatos[nombre].dropna()
            if (
                observados.empty
                or observados.map(
                    lambda valor: isinstance(valor, (bool, np.bool_))
                ).any()
            ):
                continue

            numericos = pd.to_numeric(metadatos[nombre], errors="coerce")
            if numericos.notna().sum() != len(observados):
                continue

            columna = ("Territorial", "Metadato", nombre, None, None)
            if columna in datos.columns:
                raise ValueError(f"Característica repetida: {nombre}.")

            adicionales[columna] = numericos

        if not adicionales:
            return datos

        territoriales = pd.DataFrame(adicionales, index=datos.index)
        territoriales.columns = pd.MultiIndex.from_tuples(
            list(adicionales), names=NIVELES_VARIABLE
        )

        return pd.concat([datos, territoriales], axis=1, verify_integrity=True)

    @staticmethod
    def _estandarizar(datos: pd.DataFrame) -> tuple[pd.DataFrame, tuple[Hashable, ...]]:
        """Excluir constantes y delegar el centrado y escalado en StandardScaler."""
        constantes = datos.nunique().le(1)
        utiles = datos.loc[:, ~constantes]
        if utiles.shape[1] == 0:
            raise ValueError("No quedan características con variación.")

        valores = StandardScaler().fit_transform(utiles.to_numpy(dtype=float))
        estandarizada = pd.DataFrame(valores, index=datos.index, columns=utiles.columns)

        return estandarizada, tuple(datos.columns[constantes])

    @staticmethod
    def _validar_jerarquia(
        n_grupos: int, n_unidades: int, enlace: str, distancia: str
    ) -> None:
        """Validar el corte y las combinaciones de enlace y distancia admitidas."""
        if (
            isinstance(n_grupos, bool)
            or not isinstance(n_grupos, int)
            or not 1 <= n_grupos <= n_unidades
        ):
            raise ValueError(
                "n_grupos debe estar entre uno y el número de unidades completas."
            )

        if enlace not in ("ward", "complete", "average", "single"):
            raise ValueError("Criterio de enlace desconocido.")

        if distancia not in ("euclidean", "manhattan", "cosine") or (
            enlace == "ward" and distancia != "euclidean"
        ):
            raise ValueError("Distancia inválida. Ward requiere euclidean.")

    @classmethod
    def _calcular_jerarquia(
        cls,
        datos: pd.DataFrame,
        n_grupos: int,
        enlace: Literal["ward", "complete", "average", "single"],
        distancia: Literal["euclidean", "manhattan", "cosine"],
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Ajustar la jerarquía completa y extraer sus grupos y fusiones."""
        modelo = AgglomerativeClustering(
            n_clusters=n_grupos,
            linkage=enlace,
            metric=distancia,
            compute_full_tree=True,
            compute_distances=True,
        ).fit(datos.to_numpy(dtype=float))

        grupos = pd.Series(
            np.asarray(modelo.labels_, dtype=np.int64) + 1,
            index=datos.index,
            name="Grupo",
        )

        enlaces = cls._construir_enlaces(
            np.asarray(modelo.children_, dtype=np.int64),
            np.asarray(modelo.distances_, dtype=np.float64),
            len(datos),
        )

        return grupos, enlaces

    @staticmethod
    def _construir_enlaces(
        hijos: NDArray[np.int64], distancias: NDArray[np.float64], n_unidades: int
    ) -> pd.DataFrame:
        """Construir una tabla de enlaces compatible con un dendrograma."""
        cantidades = np.ones(2 * n_unidades - 1, dtype=np.int64)

        for paso, (izquierda, derecha) in enumerate(hijos):
            cantidades[n_unidades + paso] = cantidades[izquierda] + cantidades[derecha]

        return pd.DataFrame(
            {
                "Izquierda": hijos[:, 0],
                "Derecha": hijos[:, 1],
                "Distancia": distancias,
                "Cantidad": cantidades[n_unidades:],
            }
        )

    @staticmethod
    def _silhouette(datos: pd.DataFrame, grupos: pd.Series, distancia: str) -> float:
        """Calcular silhouette solo cuando hay entre dos y n menos uno grupos."""
        if not 1 < grupos.nunique() < len(datos):
            return float("nan")

        return float(
            silhouette_score(datos.to_numpy(), grupos.to_numpy(), metric=distancia)
        )

    # =====================================================================================================
    # UTILIDADES
    # =====================================================================================================

    def obtener_numero_grupos(
        self,
        candidatos: Sequence[int] | None = None,
        *,
        enlace: Literal["ward", "complete", "average", "single"] = "ward",
        distancia: Literal["euclidean", "manhattan", "cosine"] = "euclidean",
        usar_datos_comunas: bool = True,
        tipo_tratamiento: TipoTratamientoFaltantes = "exigir_completos",
    ) -> tuple[int, pd.Series]:
        """
        Sugerir una cantidad de clústeres según silhouette sin modificar el clustering vigente.

        Parameters
        ----------
        candidatos : sequence of int, optional
            Cortes entre dos y una unidad menos que el total de unidades completas.
            Por defecto se comparan de dos a diez, hasta n menos uno.
        enlace : {'ward', 'complete', 'average', 'single'}, default='ward'
            Criterio de fusión, igual para todos los cortes.
        distancia : {'euclidean', 'manhattan', 'cosine'}, default='euclidean'
            Distancia usada en el ajuste y la evaluación. Ward exige euclidean.
        usar_datos_comunas : bool, default=True
            Añadir los mismos atributos cuantitativos que clustering_jerarquico.
        tipo_tratamiento : {'exigir_completos', 'excluir_incompletos'}, default='exigir_completos'
            Rechazar ausencias o excluir filas antes de comparar los cortes.

        Returns
        -------
        n_grupos : int
            Corte con mayor silhouette. En empates se prefiere el menor número.
        puntuaciones : pandas.Series
            Silhouette por número de grupos, ordenado de menor a mayor corte.
            Aplíquelos a clustering_jerarquico con las mismas opciones y datos.
        """
        originales = self._obtener_caracteristicas(usar_datos_comunas)
        datos = _preprocesamiento.tratar_faltantes(originales, tipo_tratamiento)

        cortes = self._obtener_candidatos(candidatos, len(datos))
        self._validar_jerarquia(cortes[0], len(datos), enlace, distancia)

        estandarizada, _ = self._estandarizar(datos)

        puntuaciones: dict[int, float] = {}

        for corte in cortes:
            grupos, _ = self._calcular_jerarquia(
                estandarizada, corte, enlace, distancia
            )
            puntuaciones[corte] = self._silhouette(estandarizada, grupos, distancia)

        resultado = pd.Series(puntuaciones, name="Silhouette", dtype=float)
        resultado.index.name = "n_grupos"

        if not np.isfinite(resultado.to_numpy()).all():
            raise ValueError("No se obtuvo un silhouette finito para todos los cortes.")

        return int(resultado.idxmax()), resultado

    def _obtener_candidatos(
        self, candidatos: Sequence[int] | None, n_unidades: int
    ) -> list[int]:
        """Obtiene cortes candidatos donde silhouette esté definido, antes de ajustar modelos."""
        solicitados = (
            list(range(2, min(self.MAXIMO_CANDIDATOS, n_unidades - 1) + 1))
            if candidatos is None
            else list(candidatos)
        )

        if not solicitados or any(
            not isinstance(corte, int) or not 2 <= corte < n_unidades
            for corte in solicitados
        ):
            raise ValueError(
                "Silhouette requiere candidatos enteros entre dos y n-1, "
                "y al menos tres unidades completas."
            )

        return sorted(set(solicitados))

    def graficar_dendrograma(
        self,
        *,
        ax: Axes | None = None,
        orientacion: Literal["top", "bottom", "left", "right"] = "top",
    ) -> Axes:
        """
        Representar la jerarquía ajustada con los nombres de sus unidades.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Ejes donde dibujar. Por defecto se crea una figura de 12 por 6 pulgadas.
        orientacion : {'top', 'bottom', 'left', 'right'}, default='top'
            Posición de la raíz del dendrograma.

        Returns
        -------
        matplotlib.axes.Axes
            Ejes para personalizar o guardar el gráfico, sin reajustar la jerarquía.
        """
        if self.grupos is None or self.enlaces.empty:
            raise RuntimeError("Primero ajuste el clustering jerárquico.")

        if orientacion not in ("top", "bottom", "left", "right"):
            raise ValueError("Orientación del dendrograma desconocida.")

        if ax is None:
            _, ax = plt.subplots(figsize=(12, 6))

        # Evitamos sugerir otro corte mediante los colores predeterminados de SciPy
        dendrogram(
            self.enlaces.to_numpy(dtype=float),
            labels=[str(unidad) for unidad in self.grupos.index],
            orientation=orientacion,
            leaf_rotation=90 if orientacion in ("top", "bottom") else 0,
            color_threshold=0,
            ax=ax,
        )

        if orientacion in ("top", "bottom"):
            ax.set_xlabel("Unidad territorial")
            ax.set_ylabel("Distancia de fusión")
        else:
            ax.set_xlabel("Distancia de fusión")
            ax.set_ylabel("Unidad territorial")

        ax.set_title("Clustering jerárquico")
        return ax
