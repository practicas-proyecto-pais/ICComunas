"""Punto de entrada del análisis de competitividad comunal."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy, deepcopy
from dataclasses import fields, replace
from pathlib import Path
from typing import Literal

import geopandas as gpd
import pandas as pd

from matplotlib import colormaps  # type: ignore[attr-defined]
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from . import _io
from ._configuracion_indices import ConfiguracionIndices
from ._constantes import UNIDAD_TERRITORIAL
from ._tipos import Metadatos
from .clustering import Clustering
from .dashboard import DashboardComuna, dashboard_comuna
from .ejecucion import EjecucionICC
from .hiperparametros import HiperparametrosICC
from .indices import Indices
from .mapas import dibujar_mapa, preparar_mapa
from .matriz_datos import MatrizDatos
from .pca import PCA
from .reduccion import Reduccion
from .robustez import AnalisisRobustez

COLUMNAS_EXTERNAS = ["Unidad Territorial", "Variable", "Subsistema", "Valor"]
COLUMNAS_ENCUESTA = ["Unidad Territorial", "Pregunta", "Valor"]


class ICC:
    """
    Clase orquestadora del ICComunas.

    Parameters
    ----------
    datos_externos : str or Path
        Fuente CSV en formato largo. Se carga sin procesar sus valores.
    datos_encuesta : str or Path, optional
        Fuente CSV de encuesta en formato largo. Omitirla crea una fuente vacía.
    preguntas_indices : str or Path, optional
        JSON con los metadatos de las preguntas. Omitirlo crea un registro vacío.
        Una encuesta con observaciones requiere los metadatos de sus preguntas
        al construir la matriz.
    datos_comunas : str or Path
        Ruta obligatoria al archivo JSON con el registro territorial.
        Se conservan solo las unidades presentes en los CSV cargados.
        Las unidades sin entrada propia, incluidas las agrupaciones,
        se incorporan con sus atributos ausentes como None.
    filtrar_nan : bool, optional
        Descartar filas con valores ausentes en los campos obligatorios de
        ambos CSV. Las ausencias en metadatos opcionales no eliminan filas.
        El filtrado se aplica durante la carga, antes de construir matrices.
        Si se omite, usa hiperparametros.filtrar_nan o False.
    hiperparametros : HiperparametrosICC, optional
        Decisiones para recalcular el análisis. Se conservan en una copia propia.
    ejecucion : EjecucionICC, optional
        Entradas alternativas y alcance del recálculo, en una copia independiente.

    Attributes
    ----------
    hiperparametros : HiperparametrosICC
        Decisiones metodológicas registradas por las etapas del análisis.
    ejecucion : EjecucionICC
        Entradas alternativas y antecedentes de las últimas ejecuciones exitosas.
    datos_comunas : dict
        Metadatos de las unidades presentes en cualquiera de las dos fuentes,
        conservando los nombres completos de las agrupaciones.
    matriz : MatrizDatos
        Preparación, alineación y normalización de las fuentes.
    reduccion, pca, clustering, indices, robustez
        Diagnóstico, componentes principales, tipologías, agregación y robustez.
    """

    # Fuentes y metadatos públicos utilizados para construir las matrices
    datos_externos: pd.DataFrame
    datos_encuesta: pd.DataFrame
    preguntas_indices: Metadatos
    datos_comunas: Metadatos

    # API pública de análisis y registro compartido de decisiones
    hiperparametros: HiperparametrosICC
    ejecucion: EjecucionICC
    matriz: MatrizDatos
    reduccion: Reduccion
    pca: PCA
    clustering: Clustering
    indices: Indices
    robustez: AnalisisRobustez

    # Carga efectiva y originales necesarios para recalcular cambios de filtrado
    filtrar_nan: bool
    _externos_sin_filtrar: pd.DataFrame
    _encuesta_sin_filtrar: pd.DataFrame
    _registro_comunas: Metadatos

    def dashboard_comuna(
        self, comuna: str, *, graficar: bool = False
    ) -> DashboardComuna:
        """
        Consultar índices, posiciones, indicadores y atributos de una comuna.

        Parameters
        ----------
        comuna : str
            Nombre exacto en el índice global ya calculado.
        graficar : bool, default=False
            Añadir un gráfico de categorías frente a sus medias comunales.

        Returns
        -------
        dict
            Tablas indice_global, indices_subsistemas e indices_categorias con
            nombres de comuna, subsistema y categoría en las filas. Incluye
            resumen, variables, datos_comunales y la tabla conjunta indices.
            Con graficar se añade figura. Las posiciones son descendentes, con
            promedio para empates y denominadores propios por índice.
            Los valores ausentes conservan su ausencia, incluida la posición.
            Los pesos registrados por variable no equivalen a pesos globales.
        """
        return dashboard_comuna(self, comuna, graficar=graficar)

    def graficar_mapa(
        self,
        cartografia: gpd.GeoDataFrame | None = None,
        *,
        columna_codigo: str = "CUT",
        axes: Sequence[Axes] | None = None,
    ) -> tuple[Axes, Axes, Axes]:
        """
        Colorear las comunas según su posición en el ranking ICC calculado.

        Parameters
        ----------
        cartografia : geopandas.GeoDataFrame, optional
            Polígonos con CRS y CUT únicos para todas las comunas del índice.
            Por defecto se carga la capa comunal del Censo 2024 del repositorio.
        columna_codigo : str, default='CUT'
            Columna de códigos comunales.
        axes : sequence of matplotlib.axes.Axes, optional
            Tres ejes de una misma figura para norte, centro y sur.

        Returns
        -------
        tuple of matplotlib.axes.Axes
            Paneles con islas, escala de posiciones y comunas sin índice en gris.
            La posición 1 corresponde al mayor índice. No reajusta el estudio.
        """
        ranking = self.indices.ranking
        if ranking is None:
            raise RuntimeError("Primero calcule el índice global del ICC.")

        if not ranking.notna().any():
            raise ValueError("No hay comunas con índice para representar el ranking.")

        mapa = preparar_mapa(
            cartografia,
            ranking.index,
            self.datos_comunas,
            ranking,
            "Posición",
            columna_codigo,
        )
        escala = Normalize(vmin=1, vmax=max(2, int(ranking.notna().sum())))
        paleta = colormaps["viridis_r"]
        colores = mapa["Posición"].map(
            lambda valor: (
                to_hex(paleta(escala(valor))) if pd.notna(valor) else "#d9d9d9"
            )
        )
        ejes = dibujar_mapa(mapa, colores, axes)
        fig = ejes[0].get_figure()
        assert isinstance(fig, Figure)
        fig.colorbar(
            ScalarMappable(norm=escala, cmap=paleta),
            ax=list(ejes),
            shrink=0.65,
            label="Posición ICC (1 = mayor índice)",
        )
        ausentes = int(ranking.isna().sum())
        if ausentes:
            fig.legend(
                handles=[
                    Patch(facecolor="#d9d9d9", label=f"Sin índice (n={ausentes})")
                ],
                loc="outside lower center",
                frameon=False,
            )

        fig.suptitle("Posiciones del ICC por comuna")
        return ejes

    def __init__(
        self,
        *,
        datos_externos: str | Path,
        datos_encuesta: str | Path | None = None,
        preguntas_indices: str | Path | None = None,
        datos_comunas: str | Path,
        filtrar_nan: bool | None = None,
        hiperparametros: HiperparametrosICC | None = None,
        ejecucion: EjecucionICC | None = None,
    ) -> None:
        """Cargar las fuentes y crear las etapas del análisis del ICC."""
        self.hiperparametros = (
            HiperparametrosICC()
            if hiperparametros is None
            else hiperparametros.copiar()
        )
        self.ejecucion = EjecucionICC() if ejecucion is None else ejecucion.copiar()

        if filtrar_nan is not None:
            self.hiperparametros.filtrar_nan = filtrar_nan

        self.filtrar_nan = self.hiperparametros.filtrar_nan

        self.datos_externos = _io.leer_csv(datos_externos, COLUMNAS_EXTERNAS)
        self.datos_encuesta = (
            pd.DataFrame(columns=COLUMNAS_ENCUESTA, dtype="string")
            if datos_encuesta is None
            else _io.leer_csv(datos_encuesta, COLUMNAS_ENCUESTA)
        )
        self._externos_sin_filtrar = self.datos_externos.copy()
        self._encuesta_sin_filtrar = self.datos_encuesta.copy()

        if self.filtrar_nan:
            self.datos_externos = self.datos_externos.dropna(
                subset=COLUMNAS_EXTERNAS
            ).reset_index(drop=True)
            self.datos_encuesta = self.datos_encuesta.dropna(
                subset=COLUMNAS_ENCUESTA
            ).reset_index(drop=True)

        self.preguntas_indices = (
            {} if preguntas_indices is None else _io.leer_metadatos(preguntas_indices)
        )
        self._registro_comunas = _io.leer_metadatos(datos_comunas)
        self.datos_comunas = self._filtrar_datos_comunas(self._registro_comunas)

        self._inicializar_etapas()

    def _inicializar_etapas(self) -> None:
        """Crear las etapas sin arrastrar resultados de un análisis anterior."""
        self.matriz = MatrizDatos(self)
        self.reduccion = Reduccion(self)
        self.pca = PCA(self)
        self.clustering = Clustering(self)
        self.indices = Indices(self)
        self.robustez = AnalisisRobustez(self)

    def _filtrar_datos_comunas(self, datos_comunas: Metadatos) -> Metadatos:
        """Alinear los metadatos territoriales con las unidades cargadas."""
        # Obtenemos las unidades territoriales de cada fuente de datos, eliminando duplicados
        unidades_territoriales = list(
            dict.fromkeys(
                unidad_territorial
                for fuente in (self.datos_externos, self.datos_encuesta)
                for unidad_territorial in fuente[UNIDAD_TERRITORIAL]
                .dropna()
                .str.strip()
                if unidad_territorial
            )
        )

        # Nombres de los atributos disponibles en el json de comunas, sin duplicados
        atributos_comuna = list(
            dict.fromkeys(
                atributo_comuna
                for metadatos_comuna in datos_comunas.values()
                for atributo_comuna in metadatos_comuna
            )
        )

        return {
            unidad_territorial: datos_comunas[unidad_territorial].copy()
            if unidad_territorial in datos_comunas
            else dict.fromkeys(atributos_comuna)
            for unidad_territorial in unidades_territoriales
        }

    def _restablecer_desde(
        self, etapa: Literal["matriz", "seleccion", "pca", "indices"]
    ) -> None:
        """Restablecer los resultados de las etapas afectadas por un cambio."""
        if etapa == "matriz":
            self.reduccion._restablecer_resultados()

        if etapa in ("matriz", "seleccion"):
            self.pca._restablecer_resultados()

        depende_de_pca = (
            etapa == "pca" and self.hiperparametros.metodo_pesos_indices == "pca"
        )
        if etapa in ("matriz", "seleccion") or depende_de_pca:
            self.indices._restablecer_resultados()

        self.robustez._restablecer_resultados()

    # =====================================================================================================
    # RECÁLCULO DEL ICC
    # =====================================================================================================

    def calcular(
        self,
        hiperparametros: HiperparametrosICC | None = None,
        *,
        ejecucion: EjecucionICC | None = None,
    ) -> pd.Series:
        """
        Completar la configuración y calcular el ICC desde las fuentes cargadas.

        Parameters
        ----------
        hiperparametros : HiperparametrosICC, optional
            Decisiones del análisis. Por defecto usa el registro principal.
            Completa las etapas necesarias que todavía no estén configuradas
            y calcula siempre hasta el índice global, mediante recalcular.
        ejecucion : EjecucionICC, optional
            Entradas alternativas. Por defecto conserva las del estudio principal.

        Returns
        -------
        pandas.Series
            Copia del índice global por unidad territorial. Las matrices,
            índices intermedios y decisiones quedan disponibles en la instancia.

        Notes
        -----
        Sin configuración previa incluye ambas fuentes, rechaza datos inválidos,
        normaliza con extremos observados, excluye constantes y usa todas las
        variables con pesos uniformes, alpha=0.5 y propagación de ausencias.
        Los límites teóricos de encuesta [1, 7] deben indicarse explícitamente.
        Ajusta PCA si se solicitan pesos PCA o contribuciones. Los diagnósticos
        de reducción solo se ejecutan si están configurados, sin decidir descartes.
        No ejecuta sensibilidad ni bootstrap. Un error conserva el análisis previo.
        """
        decisiones = replace(
            self.hiperparametros if hiperparametros is None else hiperparametros
        )
        if decisiones.matriz is None:
            decisiones.matriz = {
                "incluir_externos": True,
                "incluir_encuesta": True,
                "invalidos": "error",
            }

        if decisiones.normalizacion is None:
            decisiones.normalizacion = {"limites": None, "constantes": "excluir"}

        if decisiones.seleccion is None:
            decisiones.seleccion = {"excluir": None}

        if decisiones.indices is None:
            decisiones.indices = ConfiguracionIndices()

        requiere_pca = (
            decisiones.metodo_pesos_indices == "pca"
            or decisiones.contribuciones is not None
        )
        if requiere_pca and decisiones.pca is None:
            decisiones.pca = {
                "varianza_minima": 0.9,
                "tipo_tratamiento": "exigir_completos",
            }

        entradas = replace(
            self.ejecucion if ejecucion is None else ejecucion, nivel_indices="global"
        )
        self.recalcular(decisiones, ejecucion=entradas)
        resultado = self.indices.global_competitividad
        if resultado is None:
            raise RuntimeError("El cálculo no produjo un índice global.")

        return resultado.copy()

    def _sincronizar_seleccion(self, matriz: pd.DataFrame | None) -> None:
        """Descartar exclusiones antiguas cuando el análisis vuelve al total."""
        if matriz is None and self.reduccion.matriz_seleccionada is None:
            self.hiperparametros.seleccion = None

    def recalcular(
        self,
        hiperparametros: HiperparametrosICC | None = None,
        *,
        ejecucion: EjecucionICC | None = None,
    ) -> None:
        """
        Repetir las etapas registradas y reemplazar resultados si todas terminan.

        Parameters
        ----------
        hiperparametros : HiperparametrosICC, optional
            Decisiones alternativas. Por defecto usa la instancia principal,
            incluyendo sus modificaciones. No ejecuta sensibilidad ni bootstrap.
        ejecucion : EjecucionICC, optional
            Entradas alternativas y nivel de índices. Por defecto usa el registro
            del estudio principal.

        Notes
        -----
        Solo reemplaza los resultados si todas las etapas terminan correctamente.
        Un error conserva el análisis previo.
        """
        estudio = self._recalcular_en_temporal(hiperparametros, ejecucion=ejecucion)
        self._adoptar_estado(estudio)

    def _recalcular_en_temporal(
        self,
        hiperparametros: HiperparametrosICC | None = None,
        *,
        ejecucion: EjecucionICC | None = None,
    ) -> ICC:
        """Ejecutar las decisiones en otro estudio sin modificar el principal."""
        decisiones = (
            self.hiperparametros if hiperparametros is None else hiperparametros
        ).copiar()

        estudio = self._crear_estudio_temporal(decisiones, ejecucion)
        estudio._recalcular_etapas(decisiones)
        return estudio

    def _crear_estudio_temporal(
        self, decisiones: HiperparametrosICC, ejecucion: EjecucionICC | None = None
    ) -> ICC:
        """Aislar las entradas y crear etapas nuevas sin copiar resultados previos."""
        estudio = copy(self)

        # Separamos el registro del plan porque las etapas reemplazan sus secciones
        estudio.hiperparametros = replace(decisiones)
        entradas = self.ejecucion if ejecucion is None else ejecucion
        estudio.ejecucion = entradas.copiar()

        estudio.datos_externos = self.datos_externos.copy(deep=False)
        estudio.datos_encuesta = self.datos_encuesta.copy(deep=False)
        estudio._externos_sin_filtrar = self._externos_sin_filtrar.copy(deep=False)
        estudio._encuesta_sin_filtrar = self._encuesta_sin_filtrar.copy(deep=False)
        estudio.preguntas_indices = deepcopy(self.preguntas_indices)
        estudio.datos_comunas = deepcopy(self.datos_comunas)
        estudio._registro_comunas = deepcopy(self._registro_comunas)

        estudio._inicializar_etapas()
        return estudio

    def _adoptar_estado(self, estudio: ICC) -> None:
        """Transferir un cálculo exitoso conservando el registro y su propietario."""
        # Conservamos el registro para mantener vigentes las referencias del usuario
        registro = self.hiperparametros
        for campo in fields(HiperparametrosICC):
            setattr(registro, campo.name, getattr(estudio.hiperparametros, campo.name))

        estudio.hiperparametros = registro
        ejecucion = self.ejecucion
        for campo in fields(EjecucionICC):
            setattr(ejecucion, campo.name, getattr(estudio.ejecucion, campo.name))

        estudio.ejecucion = ejecucion
        self.__dict__.update(estudio.__dict__)

        for etapa in (
            self.matriz,
            self.reduccion,
            self.pca,
            self.clustering,
            self.indices,
            self.robustez,
        ):
            etapa.padre = self

    def _recalcular_etapas(self, decisiones: HiperparametrosICC) -> None:
        """Ejecutar en orden las decisiones explícitas del registro."""
        if decisiones.filtrar_nan != self.filtrar_nan:
            self.datos_externos = self._externos_sin_filtrar.copy(deep=False)
            self.datos_encuesta = self._encuesta_sin_filtrar.copy(deep=False)

            if decisiones.filtrar_nan:
                self.datos_externos = self.datos_externos.dropna(
                    subset=COLUMNAS_EXTERNAS
                ).reset_index(drop=True)

                self.datos_encuesta = self.datos_encuesta.dropna(
                    subset=COLUMNAS_ENCUESTA
                ).reset_index(drop=True)

            self.filtrar_nan = decisiones.filtrar_nan
            self.datos_comunas = self._filtrar_datos_comunas(self._registro_comunas)

        if decisiones.matriz is not None:
            self.matriz.construir_matriz_datos(**decisiones.matriz)
        else:
            if decisiones.fuente_externa is not None:
                self.matriz.tratar_fuente_externa(invalidos=decisiones.fuente_externa)

            if decisiones.fuente_encuesta is not None:
                self.matriz.tratar_fuente_encuesta(invalidos=decisiones.fuente_encuesta)

        if decisiones.normalizacion is not None:
            self.matriz.normalizar_matriz(**decisiones.normalizacion)

        if decisiones.correlacion is not None:
            self.reduccion.analisis_correlacion(**decisiones.correlacion)

        if decisiones.informacion is not None:
            self.reduccion.analisis_informacion(**decisiones.informacion)

        if decisiones.seleccion is not None:
            self.reduccion.seleccion_variables(**decisiones.seleccion)

        if decisiones.pca is not None:
            self.pca.construir_pca(**decisiones.pca, matriz=self.ejecucion.matriz_pca)

        if decisiones.contribuciones is not None:
            self.pca.obtener_contribuciones(**decisiones.contribuciones)

        if decisiones.clustering is not None:
            self.clustering.clustering_jerarquico(**decisiones.clustering)

        if decisiones.indices is not None:
            self._recalcular_indices(decisiones)

    def _recalcular_indices(self, decisiones: HiperparametrosICC) -> None:
        """Repetir únicamente los niveles de agregación registrados."""
        configuracion = decisiones.indices
        if configuracion is None:
            return

        nivel = self.ejecucion.nivel_indices or "global"
        if nivel not in ("categoria", "subsistema", "global"):
            raise ValueError(
                "nivel_indices debe ser 'categoria', 'subsistema' o 'global'."
            )

        if nivel == "global":
            self.indices.calcular(
                configuracion,
                matriz=self.ejecucion.matriz_indices,
                metodo_pesos=decisiones.metodo_pesos_indices,
            )
            return

        configuracion = self.indices._resolver_configuracion_pesos(
            configuracion, decisiones.metodo_pesos_indices
        )
        self.indices.indice_categoria(
            configuracion.categorias,
            pesos_variables=configuracion.pesos_variables,
            alpha=configuracion.alpha,
            faltantes=configuracion.faltantes,
            matriz=self.ejecucion.matriz_indices,
        )

        if nivel == "subsistema":
            self.indices.indice_subsistema(configuracion.pesos_categorias)

        self.hiperparametros.indices = deepcopy(decisiones.indices)
        self.hiperparametros.metodo_pesos_indices = decisiones.metodo_pesos_indices
