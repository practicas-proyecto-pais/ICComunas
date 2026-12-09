"""Tipologías comunales mediante clustering jerárquico de características numéricas."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from textwrap import fill
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import numpy as np
import pandas as pd
import geopandas as gpd
from matplotlib import colormaps  # type: ignore[attr-defined]
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
        Estudio con una matriz construida y los atributos del perfil comunal.

    Attributes
    ----------
    grupos : pandas.Series or None
        Grupo por unidad utilizada, numerado desde uno. Las excluidas no se etiquetan.
    enlaces : pandas.DataFrame
        Hijos, distancia y cantidad de unidades de cada fusión, para un dendrograma.
        Las hojas corresponden al orden de grupos.index.
    perfiles : pandas.DataFrame
        Promedios por grupo de los atributos comunales en sus unidades originales.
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
    _grupos: pd.Series | None
    _enlaces: pd.DataFrame
    _perfiles: pd.DataFrame
    _perfil_comparado: pd.DataFrame
    _silhouette_ajuste: float | None
    _perfil_ajustado: pd.DataFrame | None
    _unidades_ajustadas: pd.Index | None

    # Exclusiones que condicionan la interpretación del ajuste
    _variables_constantes: tuple[Hashable, ...]
    _unidades_excluidas: tuple[Hashable, ...]

    def __init__(self, padre: ICC) -> None:
        """Inicializar los resultados del clustering vinculado al estudio."""
        self.padre = padre
        self._restablecer_resultados()

    def _restablecer_resultados(self) -> None:
        """Retirar los resultados de un ajuste que dejó de estar vigente."""
        self._grupos = None
        self._enlaces = pd.DataFrame()
        self._perfiles = pd.DataFrame()
        self._perfil_comparado = pd.DataFrame()
        self._silhouette_ajuste = None
        self._perfil_ajustado = None
        self._unidades_ajustadas = None
        self._variables_constantes = ()
        self._unidades_excluidas = ()

    def _comprobar_vigencia(self) -> None:
        """Invalidar resultados si cambian las unidades o el perfil del ajuste."""
        if self._unidades_ajustadas is None:
            return

        matriz = self.padre.matriz.matriz_completa
        perfil = pd.DataFrame.from_dict(self.padre.datos_comunas, orient="index")
        perfil = perfil.reindex(self._unidades_ajustadas)
        if (
            matriz is None
            or self._perfil_ajustado is None
            or not matriz.index.equals(self._unidades_ajustadas)
            or not perfil.equals(self._perfil_ajustado)
        ):
            self._restablecer_resultados()

    @property
    def grupos(self) -> pd.Series | None:
        """Consultar los grupos del perfil y las unidades vigentes."""
        self._comprobar_vigencia()
        return self._grupos

    @property
    def enlaces(self) -> pd.DataFrame:
        """Consultar la jerarquía si sus entradas siguen vigentes."""
        self._comprobar_vigencia()
        return self._enlaces

    @property
    def perfiles(self) -> pd.DataFrame:
        """Consultar las medias por grupo en las unidades originales."""
        self._comprobar_vigencia()
        return self._perfiles

    @property
    def silhouette(self) -> float | None:
        """Consultar la separación del ajuste vigente en su escala transformada."""
        self._comprobar_vigencia()
        return self._silhouette_ajuste

    @property
    def variables_constantes(self) -> tuple[Hashable, ...]:
        """Consultar los atributos omitidos por ser constantes en el ajuste vigente."""
        self._comprobar_vigencia()
        return self._variables_constantes

    @property
    def unidades_excluidas(self) -> tuple[Hashable, ...]:
        """Consultar las unidades sin grupo por ausencias en el perfil vigente."""
        self._comprobar_vigencia()
        return self._unidades_excluidas

    # =====================================================================================================
    # CLUSTERING JERÁRQUICO
    # =====================================================================================================

    def clustering_jerarquico(
        self,
        n_grupos: int,
        *,
        enlace: Literal["ward", "complete", "average", "single"] = "ward",
        distancia: Literal["euclidean", "manhattan", "cosine"] = "euclidean",
        logaritmos: Sequence[str] | None = None,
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
        logaritmos : sequence of str, optional
            Atributos positivos a transformar con logaritmo natural antes de
            estandarizar. Los perfiles conservan las unidades originales.
        tipo_tratamiento : {'exigir_completos', 'excluir_incompletos'}, default='exigir_completos'
            Rechazar ausencias o excluir sus filas, sin imputar ni asignarles grupos.

        Returns
        -------
        pandas.Series
            Grupos de las unidades con perfil completo. No se utilizan los
            indicadores del índice ni se asignan grupos a las unidades excluidas.
        """
        originales = self._obtener_caracteristicas()
        datos = _preprocesamiento.tratar_faltantes(originales, tipo_tratamiento)
        self._validar_jerarquia(n_grupos, len(datos), enlace, distancia)

        transformada = self._transformar_logaritmos(datos, logaritmos)
        estandarizada, constantes = self._estandarizar(transformada)
        grupos, enlaces = self._calcular_jerarquia(
            estandarizada, n_grupos, enlace, distancia
        )

        perfiles = datos.groupby(grupos, sort=True).mean()
        perfil_comparado = estandarizada.groupby(grupos, sort=True).mean().T
        perfil_comparado.attrs["logaritmos"] = (
            () if logaritmos is None else tuple(logaritmos)
        )
        silhouette = self._silhouette(estandarizada, grupos, distancia)

        parametros = ParametrosClustering(
            n_grupos=n_grupos,
            enlace=enlace,
            distancia=distancia,
            logaritmos=None if logaritmos is None else list(logaritmos),
            tipo_tratamiento=tipo_tratamiento,
        )

        # Confirmamos el ajuste y sus entradas cuando todos los resultados son válidos
        self._grupos, self._enlaces, self._perfiles = grupos, enlaces, perfiles
        self._perfil_comparado = perfil_comparado
        self._silhouette_ajuste = silhouette
        self._unidades_ajustadas = originales.index.copy()
        self._perfil_ajustado = (
            pd.DataFrame.from_dict(self.padre.datos_comunas, orient="index")
            .reindex(originales.index)
            .copy(deep=True)
        )
        self._variables_constantes = constantes
        self._unidades_excluidas = tuple(
            originales.index.difference(datos.index, sort=False)
        )

        if self is self.padre.clustering:
            self.padre.hiperparametros.clustering = parametros

        return grupos.copy()

    def _obtener_caracteristicas(self) -> pd.DataFrame:
        """Alinear el perfil cuantitativo con las unidades de la matriz construida."""
        matriz = self.padre.matriz.matriz_completa
        if matriz is None:
            raise RuntimeError("Primero construya la matriz de datos.")

        datos = self._agregar_datos_territoriales(pd.DataFrame(index=matriz.index))
        return _preprocesamiento.preparar_matriz(datos, permitir_nan=True)

    @staticmethod
    def _transformar_logaritmos(
        datos: pd.DataFrame, logaritmos: Sequence[str] | None
    ) -> pd.DataFrame:
        """Aplicar logaritmo natural a atributos positivos, conservando los datos."""
        if isinstance(logaritmos, str):
            raise TypeError("logaritmos debe ser una secuencia de nombres.")

        nombres = [] if logaritmos is None else list(logaritmos)
        disponibles = datos.columns.get_level_values("Variable")
        desconocidos = set(nombres).difference(disponibles)
        if desconocidos:
            raise ValueError(
                f"Atributos desconocidos para logaritmo: {sorted(desconocidos)}."
            )

        columnas = datos.columns[disponibles.isin(nombres)]
        resultado = datos.copy()
        if len(columnas):
            valores = resultado.loc[:, columnas]
            if (valores <= 0).any().any():
                raise ValueError(
                    "El logaritmo requiere atributos estrictamente positivos."
                )

            resultado.loc[:, columnas] = np.log(valores)

        return resultado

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

        return territoriales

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
        logaritmos: Sequence[str] | None = None,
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
        logaritmos : sequence of str, optional
            Misma transformación previa a estandarizar que clustering_jerarquico.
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
        originales = self._obtener_caracteristicas()
        datos = _preprocesamiento.tratar_faltantes(originales, tipo_tratamiento)

        cortes = self._obtener_candidatos(candidatos, len(datos))
        self._validar_jerarquia(cortes[0], len(datos), enlace, distancia)

        transformada = self._transformar_logaritmos(datos, logaritmos)
        estandarizada, _ = self._estandarizar(transformada)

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

        return int(cast(int, resultado.idxmax())), resultado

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

    @staticmethod
    def _grupos_nodos(
        enlaces: NDArray[np.float64], grupos: pd.Series
    ) -> dict[int, int | None]:
        """Identificar los nodos que contienen solo comunas de un mismo grupo."""
        pertenencia: dict[int, int | None] = {
            i: int(grupo) for i, grupo in enumerate(grupos.to_numpy())
        }

        for i, fila in enumerate(enlaces):
            izquierda, derecha = pertenencia[int(fila[0])], pertenencia[int(fila[1])]
            pertenencia[len(grupos) + i] = izquierda if izquierda == derecha else None

        return pertenencia

    def obtener_comunas_por_grupo(self) -> dict[int, list[Hashable]]:
        """
        Obtener todas las comunas de cada grupo del ajuste vigente.

        Returns
        -------
        dict of int to list
            Grupos ordenados por identificador y sus comunas en el orden del
            ajuste. Las unidades excluidas no se incluyen. Las listas son copias.
        """
        grupos = self.grupos
        if grupos is None:
            raise RuntimeError("Primero ajuste el clustering jerárquico.")

        return {
            g: grupos.index[grupos.eq(g)].tolist()
            for g in sorted(int(g) for g in grupos.unique())
        }

    def obtener_perfil_comparado(self) -> pd.DataFrame:
        """
        Obtener las medias estandarizadas por atributo y grupo del ajuste vigente.

        Returns
        -------
        pandas.DataFrame
            Atributos del clustering en las filas y grupos en las columnas.
            Utiliza los logaritmos y la estandarización del ajuste, con media
            cero y desviación poblacional uno sobre las comunas agrupadas.
        """
        if self.grupos is None:
            raise RuntimeError("Primero ajuste el clustering jerárquico.")

        return self._perfil_comparado.copy(deep=True)

    # =====================================================================================================
    # VISUALIZACIÓN
    # =====================================================================================================

    @property
    def colores_grupos(self) -> dict[int, str]:
        """Obtener colores consistentes para los grupos del ajuste vigente."""
        grupos = self.grupos
        if grupos is None:
            raise RuntimeError("Primero ajuste el clustering jerárquico.")

        etiquetas = sorted(int(g) for g in grupos.unique())
        paleta = colormaps["tab10" if len(etiquetas) <= 10 else "turbo"]
        posiciones = (
            range(len(etiquetas))
            if len(etiquetas) <= 10
            else np.linspace(0, 1, len(etiquetas))
        )

        return {
            g: to_hex(paleta(p)) for g, p in zip(etiquetas, posiciones, strict=True)
        }

    def graficar_dendrograma(
        self,
        *,
        ax: Axes | None = None,
        orientacion: Literal["top", "bottom", "left", "right"] = "top",
    ) -> Axes:
        """
        Representar el árbol completo con una hoja por comuna y colores por grupo.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Ejes donde dibujar. Por defecto se crea una figura de 12 por 6 pulgadas.
        orientacion : {'top', 'bottom', 'left', 'right'}, default='top'
            Posición de la raíz del dendrograma.

        Returns
        -------
        matplotlib.axes.Axes
            Ejes para personalizar o guardar el gráfico. Conserva las fusiones
            originales y muestra en gris las ramas que unen grupos distintos.
        """
        grupos = self.grupos
        if grupos is None or self.enlaces.empty:
            raise RuntimeError("Primero ajuste el clustering jerárquico.")

        if orientacion not in ("top", "bottom", "left", "right"):
            raise ValueError("Orientación del dendrograma desconocida.")

        if ax is None:
            _, ax = plt.subplots(figsize=(12, 6))

        enlaces = self.enlaces.to_numpy(dtype=float)
        colores = self.colores_grupos
        pertenencia = self._grupos_nodos(enlaces, grupos)

        def color_nodo(nodo: int) -> str:
            """Colorear según los grupos guardados, incluso con distancias empatadas."""
            etiqueta = pertenencia[nodo]
            return colores[etiqueta] if etiqueta is not None else "#777777"

        dibujo = dendrogram(
            enlaces,
            labels=[str(unidad) for unidad in grupos.index],
            orientation=orientacion,
            leaf_rotation=90 if orientacion in ("top", "bottom") else 0,
            link_color_func=color_nodo,
            ax=ax,
        )

        textos = (
            ax.get_xticklabels()
            if orientacion in ("top", "bottom")
            else ax.get_yticklabels()
        )

        for texto, nodo in zip(textos, dibujo["leaves"], strict=True):
            texto.set_color(color_nodo(nodo))

        leyenda = [
            Line2D(
                [0],
                [0],
                color=color,
                lw=3,
                label=f"Grupo {g} (n={int(grupos.eq(g).sum())})",
            )
            for g, color in colores.items()
        ]

        if len(colores) > 1:
            leyenda.append(
                Line2D([0], [0], color="#777777", lw=2, label="Fusión entre grupos")
            )

        ax.legend(handles=leyenda, loc="upper right")
        if orientacion in ("top", "bottom"):
            ax.set_xlabel("Unidad territorial")
            ax.set_ylabel("Distancia de fusión")
        else:
            ax.set_xlabel("Distancia de fusión")
            ax.set_ylabel("Unidad territorial")

        ax.set_title("Clustering jerárquico")
        return ax

    def graficar_perfil_comparado(self, *, ax: Axes | None = None) -> Axes:
        """
        Comparar las medias estandarizadas de los grupos mediante un mapa de calor.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Ejes donde dibujar. Por defecto se crea una figura de 10 por 12 pulgadas.

        Returns
        -------
        matplotlib.axes.Axes
            Ejes con el perfil comparado y una escala simétrica alrededor de cero.
            Los rótulos indican los atributos con logaritmo y los colores del
            dendrograma identifican los grupos.
        """
        perfil = self.obtener_perfil_comparado()
        comunas = self.obtener_comunas_por_grupo()
        colores = self.colores_grupos

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 12), layout="constrained")

        limite = max(1.0, float(perfil.abs().max().max()))
        imagen = ax.imshow(
            perfil.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limite, vmax=limite
        )

        ax.set_yticks(
            range(len(perfil)),
            labels=[
                fill(str(a) + (" [log]" if a in perfil.attrs["logaritmos"] else ""), 48)
                for a in perfil.index.get_level_values("Variable")
            ],
        )
        ax.set_xticks(
            range(len(perfil.columns)),
            labels=[f"Grupo {g} (n={len(comunas[int(g)])})" for g in perfil.columns],
        )

        for etiqueta, grupo in zip(ax.get_xticklabels(), perfil.columns, strict=True):
            etiqueta.set_color(colores[int(grupo)])

        ax.tick_params(labelsize=9)
        ax.set_title("Perfil comparado de los grupos")
        plt.colorbar(
            imagen,
            ax=ax,
            shrink=0.65,
            label="Media estandarizada respecto de las comunas del ajuste",
        )
        return ax

    @staticmethod
    def _normalizar_cut(codigos: pd.Series) -> pd.Series:
        """Validar códigos enteros y representarlos con cinco dígitos."""
        numeros = pd.to_numeric(codigos, errors="coerce")
        if (
            numeros.isna().any()
            or numeros.mod(1).ne(0).any()
            or not numeros.between(1, 99999).all()
        ):
            raise ValueError(
                "Los códigos CUT deben ser enteros válidos de hasta cinco dígitos."
            )

        return numeros.astype("int64").astype("string").str.zfill(5)

    def _preparar_mapa(
        self, cartografia: gpd.GeoDataFrame, columna_codigo: str
    ) -> gpd.GeoDataFrame:
        """Unir los polígonos con el universo analizado mediante códigos CUT únicos."""
        grupos = self.grupos
        if grupos is None:
            raise RuntimeError("Primero ajuste el clustering jerárquico.")

        matriz = self.padre.matriz.matriz_completa
        assert matriz is not None

        metadatos = pd.DataFrame.from_dict(self.padre.datos_comunas, orient="index")
        metadatos = metadatos.reindex(matriz.index)

        if "Codigo" not in metadatos or columna_codigo not in cartografia:
            raise ValueError(
                "Se requieren códigos CUT en los datos comunales y la cartografía."
            )

        if cartografia.crs is None:
            raise ValueError("La cartografía debe declarar su sistema de coordenadas.")

        codigos = self._normalizar_cut(metadatos["Codigo"])
        mapa = cartografia[[columna_codigo, cartografia.geometry.name]].copy()
        mapa["CUT"] = self._normalizar_cut(mapa[columna_codigo])

        if codigos.duplicated().any() or mapa["CUT"].duplicated().any():
            raise ValueError("Los códigos CUT deben ser únicos por comuna.")

        ausentes = sorted(set(codigos).difference(mapa["CUT"]))
        if ausentes:
            raise ValueError(f"Faltan polígonos para las comunas con CUT: {ausentes}.")

        mapa = mapa.loc[mapa["CUT"].isin(codigos)].copy()
        if (
            mapa.geometry.isna().any()
            or mapa.geometry.is_empty.any()
            or not mapa.geometry.is_valid.all()
            or not mapa.geom_type.isin(["Polygon", "MultiPolygon"]).all()
        ):
            raise ValueError("Se requieren polígonos comunales válidos y no vacíos.")

        grupos_por_cut = pd.Series(grupos.to_numpy(), index=codigos.loc[grupos.index])
        mapa["Grupo"] = mapa["CUT"].map(grupos_por_cut).astype("Int64")
        return mapa.to_crs(4326)

    def _dibujar_panel_mapa(
        self,
        mapa: gpd.GeoDataFrame,
        ax: Axes,
        limites: tuple[float, float, float, float],
    ) -> None:
        """Recortar los polígonos para dibujarlos sin modificar su asignación de grupo."""
        vista = mapa.clip(limites)
        if not vista.empty:
            colores = vista["Grupo"].map(self.colores_grupos).fillna("#d9d9d9")
            vista.plot(ax=ax, color=colores, edgecolor="#606060", linewidth=0.25)

        ax.set_xlim(limites[0], limites[2])
        ax.set_ylim(limites[1], limites[3])
        ax.set_axis_off()

    def graficar_mapa(
        self,
        cartografia: gpd.GeoDataFrame,
        *,
        columna_codigo: str = "CUT",
        axes: Sequence[Axes] | None = None,
    ) -> tuple[Axes, Axes, Axes]:
        """
        Representar los grupos existentes sobre un mapa comunal de Chile.

        Parameters
        ----------
        cartografia : geopandas.GeoDataFrame
            Polígonos con CRS declarado y un CUT único por comuna. Debe cubrir
            todo el universo de la matriz, incluidas las comunas sin grupo.
        columna_codigo : str, default='CUT'
            Columna con códigos comunales enteros o texto con cinco dígitos.
        axes : sequence of matplotlib.axes.Axes, optional
            Tres ejes de una misma figura para norte, centro y sur. Por defecto
            se crea una figura de 12 por 10 pulgadas.

        Returns
        -------
        tuple of matplotlib.axes.Axes
            Ejes de los tres paneles, con recuadros de Rapa Nui y Juan Fernández.
            Las comunas sin grupo aparecen en gris.
        """
        mapa = self._preparar_mapa(cartografia, columna_codigo)

        if axes is None:
            fig, creados = plt.subplots(1, 3, figsize=(12, 10), layout="constrained")
            ejes = list(creados)
        else:
            ejes = list(axes)
            if len(ejes) != 3 or any(e.figure is not ejes[0].figure for e in ejes):
                raise ValueError("Se requieren tres ejes de una misma figura.")

            fig = cast(Figure, ejes[0].figure)

        paneles = [
            ("Norte", (-74.0, -32.0, -66.7, -17.0)),
            ("Centro", (-74.9, -41.5, -69.4, -32.0)),
            ("Sur", (-76.5, -56.5, -66.0, -41.5)),
        ]

        for ax, (titulo, limites) in zip(ejes, paneles, strict=True):
            self._dibujar_panel_mapa(mapa, ax, limites)
            ax.set_title(titulo)

        islas = [
            ("05201", "Rapa Nui", (-109.5, -27.25, -109.2, -27.0)),
            ("05104", "Juan Fernández", (-80.95, -33.92, -78.65, -33.5)),
        ]

        posiciones = [(0.01, 0.04, 0.28, 0.20), (0.02, 0.65, 0.33, 0.20)]

        for ax, (codigo, titulo, limites), posicion in zip(ejes, islas, posiciones):
            if mapa["CUT"].eq(codigo).any():
                recuadro = ax.inset_axes(posicion)

                self._dibujar_panel_mapa(
                    mapa.loc[mapa["CUT"].eq(codigo)], recuadro, limites
                )

                recuadro.set_title(titulo, fontsize=9)
                recuadro.set_axis_on()
                recuadro.set_xticks([])
                recuadro.set_yticks([])
                recuadro.set_xlabel("")
                recuadro.set_ylabel("")

                for borde in recuadro.spines.values():
                    borde.set_color("#aaaaaa")
                    borde.set_linewidth(0.6)

        grupos = self.obtener_comunas_por_grupo()
        leyenda = [
            Patch(facecolor=color, label=f"Grupo {g} (n={len(grupos[g])})")
            for g, color in self.colores_grupos.items()
        ]

        sin_grupo = int(mapa["Grupo"].isna().sum())
        if sin_grupo:
            leyenda.append(
                Patch(facecolor="#d9d9d9", label=f"Sin grupo (n={sin_grupo})")
            )

        fig.legend(handles=leyenda, loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle("Distribución territorial de los grupos")

        return ejes[0], ejes[1], ejes[2]
