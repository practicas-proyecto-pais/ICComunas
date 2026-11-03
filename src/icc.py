"""Punto de entrada del análisis de competitividad comunal."""

from typing import Literal

from . import _io
from ._tipos import UNIDAD_TERRITORIAL, Metadatos, Ruta
from .analisis_robustez import AnalisisRobustez
from .clustering import Clustering
from .indices import Indices
from .matriz_datos import MatrizDatos
from .pca import PCA
from .reduccion import Reduccion

COLUMNAS_EXTERNAS = ["Unidad Territorial", "Variable", "Subsistema", "Valor"]
COLUMNAS_ENCUESTA = ["Unidad Territorial", "Pregunta", "Valor"]


class ICC:
    """
    Clase orquestadora del ICComunas.

    Parameters
    ----------
    datos_externos, datos_encuesta : str or Path
        Fuentes CSV en formato largo; se cargan sin procesar sus valores.
    preguntas_indices : str or Path
        Ruta obligatoria al archivo JSON con los metadatos de las preguntas.
    datos_comunas : str or Path
        Ruta obligatoria al archivo JSON con el registro territorial.
        Se conservan solo las unidades presentes en los CSV cargados.
        Las unidades sin entrada propia, incluidas las agrupaciones,
        se incorporan con sus atributos ausentes como None.
    filtrar_nan : bool, default=False
        Descartar filas con valores ausentes en los campos obligatorios de
        ambos CSV. Las ausencias en metadatos opcionales no eliminan filas.
        El filtrado se aplica durante la carga, antes de construir matrices.

    Attributes
    ----------
    datos_comunas : dict
        Metadatos de las unidades presentes en cualquiera de las dos fuentes,
        conservando los nombres completos de las agrupaciones.
    matriz : MatrizDatos
        Preparación, alineación y normalización de las fuentes.
    reduccion, pca, clustering, indices, robustez
        Diagnóstico, componentes principales, agrupamiento, agregación y robustez.
    """

    def __init__(
        self,
        *,
        datos_externos: Ruta,
        datos_encuesta: Ruta,
        preguntas_indices: Ruta,
        datos_comunas: Ruta,
        filtrar_nan: bool = False,
    ) -> None:
        """Cargar las fuentes y crear las etapas del análisis del ICC."""
        self.filtrar_nan = filtrar_nan
        self.datos_externos = _io.leer_csv(datos_externos, COLUMNAS_EXTERNAS)
        self.datos_encuesta = _io.leer_csv(datos_encuesta, COLUMNAS_ENCUESTA)

        if filtrar_nan:
            self.datos_externos = self.datos_externos.dropna(
                subset=COLUMNAS_EXTERNAS
            ).reset_index(drop=True)
            self.datos_encuesta = self.datos_encuesta.dropna(
                subset=COLUMNAS_ENCUESTA
            ).reset_index(drop=True)

        self.preguntas_indices = _io.leer_metadatos(preguntas_indices)
        self.datos_comunas = self._filtrar_datos_comunas(
            _io.leer_metadatos(datos_comunas)
        )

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
        self, etapa: Literal["matriz", "seleccion", "pca", "clustering", "indices"]
    ) -> None:
        """Restablecer los resultados de las etapas afectadas por un cambio."""
        if etapa == "matriz":
            self.reduccion._restablecer_resultados()

        if etapa in ("matriz", "seleccion"):
            self.pca._restablecer_resultados()
            self.clustering._restablecer_resultados()

        if etapa in ("matriz", "seleccion", "pca"):
            self.indices._restablecer_resultados()

        self.robustez._restablecer_resultados()
