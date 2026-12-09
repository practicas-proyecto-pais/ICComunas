"""Construcción de matrices territoriales a partir de las fuentes largas."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd

from . import _io
from ._constantes import NIVELES_VARIABLE, UNIDAD_TERRITORIAL
from ._tipos import (
    Sentido,
    TipoDatoInvalido,
    TuplaVariable,
    Variable,
)
from .hiperparametros import ParametrosNormalizacion

if TYPE_CHECKING:
    from .icc import ICC

CLAVES_EXTERNAS = [UNIDAD_TERRITORIAL, "Subsistema", "Variable"]


class MatrizDatos:
    """
    Preparar las matrices externas, de encuesta y normalizadas.

    Parameters
    ----------
    padre : ICC
        Instancia que contiene los datos originales y sus metadatos.

    Attributes
    ----------
    matriz_completa, matriz_completa_normalizada : pandas.DataFrame or None
        Unión de fuentes y puntajes orientados al intervalo [0, 100], con columnas
        identificadas por (Subsistema, Fuente, Variable, Sentido, Categoría).
    atributos : pandas.DataFrame
        Descripción y otros metadatos de referencia por variable, sin incorporarlos
        a sus identificadores ni a los valores numéricos. La columna Fuente de
        los datos se conserva como fuente_original, distinta del tipo de fuente.
    parametros_normalizacion : pandas.DataFrame
        Límites, sentidos y motivos de exclusión de la última normalización.
    """

    # Estudio compartido con las demás etapas
    padre: ICC

    # Matrices y metadatos públicos utilizados por las etapas de análisis
    matriz_completa: pd.DataFrame | None
    matriz_completa_normalizada: pd.DataFrame | None
    atributos: pd.DataFrame

    # Registro público de límites y exclusiones de la normalización
    parametros_normalizacion: pd.DataFrame

    # Metadatos necesarios para ensamblar las fuentes y notificar cambios al ICC
    _atributos_variables_externas: pd.DataFrame
    _atributos_variables_encuesta: pd.DataFrame

    def __init__(self, padre: ICC) -> None:
        """Inicializar las matrices y metadatos del estudio."""
        self.padre = padre

        self.matriz_completa = None
        self.matriz_completa_normalizada = None
        self.atributos = pd.DataFrame()
        self.parametros_normalizacion = pd.DataFrame()
        self._atributos_variables_externas = pd.DataFrame()
        self._atributos_variables_encuesta = pd.DataFrame()

    def _restablecer_matrices(self) -> None:
        """Restablecer las matrices derivadas y los resultados dependientes de los datos de entrada."""
        self.matriz_completa = None
        self.matriz_completa_normalizada = None
        self.atributos = pd.DataFrame()
        self.parametros_normalizacion = pd.DataFrame()
        self.padre._restablecer_desde("matriz")

    # =====================================================================================================
    # TRATAMIENTO DE FUENTES EXTERNAS E INTERNAS
    # =====================================================================================================

    @staticmethod
    def _preparar_claves(datos: pd.DataFrame, claves: list[str]) -> pd.DataFrame:
        """Validar y limpiar los identificadores de una fuente larga."""
        _io.validar_columnas(datos, [*claves, "Valor"])

        resultado = datos.copy()
        for clave in claves:
            resultado[clave] = resultado[clave].astype("string").str.strip()
            if resultado[clave].isna().any() or resultado[clave].eq("").any():
                raise ValueError(f"Hay identificadores vacíos en {clave}.")

        return resultado

    @staticmethod
    def _pivotar(
        datos: pd.DataFrame,
        tipo_fuente: Literal["Externa", "Encuesta"],
    ) -> pd.DataFrame:
        """Convertir una fuente larga en una matriz territorial por variable."""
        formato_largo = datos.assign(Fuente=tipo_fuente)
        formato_matriz = formato_largo.pivot(
            index=UNIDAD_TERRITORIAL, columns=NIVELES_VARIABLE, values="Valor"
        )

        return formato_matriz.astype(float)

    @staticmethod
    def _preparar_sentido(
        datos: pd.DataFrame, invalidos: TipoDatoInvalido
    ) -> pd.DataFrame:
        """Aplicar la política de inválidos a la orientación de los indicadores."""
        resultado = datos.copy()

        if "Sentido" not in resultado:
            resultado["Sentido"] = np.nan

        sentidos = resultado["Sentido"].astype("string").str.strip().str.lower()
        sentidos = sentidos.mask(sentidos.eq(""))

        validos = sentidos.isin(("positivo", "negativo"))
        no_validos = ~validos & (sentidos.notna() | resultado["Valor"].notna())
        if no_validos.any() and invalidos == "error":
            raise ValueError("Sentido ausente o inválido en las fuentes de datos.")

        resultado["Sentido"] = sentidos.astype(object).where(validos, np.nan)
        return resultado

    @staticmethod
    def _normalizar_atributos(atributos: pd.DataFrame) -> pd.DataFrame:
        """Unificar los atributos compartidos sin aceptar alias ambiguos."""
        equivalencias = {
            "sentido": "Sentido",
            "categoría": "Categoría",
            "categoria": "Categoría",
            "descripción": "Descripción",
            "descripcion": "Descripción",
        }

        columnas = cast(list[str], atributos.columns.to_list())
        nombres = {
            columna: equivalencias.get(columna.strip().casefold(), columna)
            for columna in columnas
        }

        resultado = atributos.rename(columns=nombres)
        if resultado.columns.has_duplicates:
            raise ValueError("Hay atributos duplicados tras unificar sus nombres.")

        if "Descripción" not in resultado:
            resultado["Descripción"] = np.nan

        return resultado

    @staticmethod
    def _preparar_categoria(datos: pd.DataFrame) -> pd.DataFrame:
        """Conservar las categorías declaradas y las asignaciones pendientes."""
        resultado = datos.copy()
        if "Categoría" not in resultado:
            resultado["Categoría"] = np.nan

        categorias = resultado["Categoría"]
        if not all(isinstance(valor, str) for valor in categorias.dropna()):
            raise ValueError("Las categorías deben ser textos o valores nulos.")

        categorias = categorias.astype("string").str.strip()
        categorias = categorias.mask(categorias.eq("")).astype(object)
        resultado["Categoría"] = categorias.where(categorias.notna(), np.nan)
        return resultado

    def tratar_fuente_externa(self, *, invalidos: TipoDatoInvalido) -> pd.DataFrame:
        """
        Pivotar los indicadores externos sin agregar duplicados.

        Parameters
        ----------
        invalidos : {'error', 'faltante'}
            Rechazar valores o sentidos inválidos, o conservarlos como NaN.

        Returns
        -------
        pandas.DataFrame
            Matriz externa. Se rechazan observaciones repetidas de una misma
            variable y comuna. Su agregación requiere una decisión previa.
        """
        matriz, atributos = self._procesar_fuente_externa(invalidos)
        self._atributos_variables_externas = atributos
        self._restablecer_matrices()
        self.padre.hiperparametros.fuente_externa = invalidos

        return matriz.copy()

    def _procesar_fuente_externa(
        self, invalidos: TipoDatoInvalido
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Preparar la fuente externa sin modificar el análisis vigente."""
        datos_externos = self._preparar_claves(
            self._normalizar_atributos(self.padre.datos_externos), CLAVES_EXTERNAS
        )
        datos_externos["Valor"] = _io.tratar_datos_no_validos(
            datos_externos["Valor"], invalidos
        )

        if datos_externos.duplicated(CLAVES_EXTERNAS).any():
            raise ValueError(
                "Hay indicadores externos repetidos por comuna y variable."
            )

        datos_externos = self._preparar_sentido(datos_externos, invalidos)
        datos_externos = self._preparar_categoria(datos_externos)
        atributos_externos = self._extraer_atributos(datos_externos, "Externa")
        matriz = self._pivotar(datos_externos, tipo_fuente="Externa")

        return matriz, atributos_externos.reindex(matriz.columns)

    @staticmethod
    def _extraer_atributos(
        datos: pd.DataFrame, tipo_fuente: Literal["Externa", "Encuesta"]
    ) -> pd.DataFrame:
        """Indexar los atributos de una fuente y comprobar su consistencia."""
        if "Fuente" in datos:
            if "fuente_original" in datos:
                raise ValueError(
                    "Fuente y fuente_original identifican el mismo atributo."
                )

            datos = datos.rename(columns={"Fuente": "fuente_original"})

        datos = datos.assign(Fuente=tipo_fuente)
        atributos = cast(
            list[str],
            [
                nombre_columna
                for nombre_columna in datos
                if nombre_columna
                not in (UNIDAD_TERRITORIAL, "Valor", *NIVELES_VARIABLE)
            ],
        )
        metadatos = datos[[*NIVELES_VARIABLE, *atributos]].drop_duplicates()
        if metadatos.duplicated(["Subsistema", "Fuente", "Variable"]).any():
            raise ValueError("Los metadatos de una variable son inconsistentes.")

        if tipo_fuente == "Externa":
            metadatos = metadatos.rename(
                columns={columna: columna.lower() for columna in atributos}
            )

        return MatrizDatos._normalizar_atributos(metadatos).set_index(NIVELES_VARIABLE)

    def tratar_fuente_encuesta(self, *, invalidos: TipoDatoInvalido) -> pd.DataFrame:
        """
        Pivotar los valores de encuesta ya agregados y ponderados.

        Parameters
        ----------
        invalidos : {'error', 'faltante'}
            Tratamiento de valores no numéricos, infinitos, fuera de [1, 7]
            y sentidos ausentes o inválidos.

        Returns
        -------
        pandas.DataFrame
            Valores originales por unidad territorial y pregunta, con NaN
            para las ausencias. No se recalculan promedios ni se aplican pesos.

        Raises
        ------
        ValueError
            Si hay observaciones repetidas para una unidad y pregunta.
        """
        matriz, atributos = self._procesar_fuente_encuesta(invalidos)
        self._atributos_variables_encuesta = atributos
        self._restablecer_matrices()
        self.padre.hiperparametros.fuente_encuesta = invalidos

        return matriz.copy()

    def _procesar_fuente_encuesta(
        self, invalidos: TipoDatoInvalido
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Preparar la encuesta sin modificar el análisis vigente."""
        datos = self._preparar_claves(
            self.padre.datos_encuesta, [UNIDAD_TERRITORIAL, "Pregunta"]
        )
        if datos.duplicated([UNIDAD_TERRITORIAL, "Pregunta"]).any():
            raise ValueError(
                "Hay valores de encuesta repetidos por unidad territorial y pregunta."
            )

        atributos_encuesta = self._extraer_atributos_encuesta(datos)
        datos["Variable"] = datos["Pregunta"]
        datos = datos.drop(columns="Pregunta").join(
            atributos_encuesta, on="Variable", validate="many_to_one"
        )
        valores = _io.tratar_datos_no_validos(datos["Valor"], invalidos)

        fuera_rango = valores.notna() & ~valores.between(1, 7)
        if fuera_rango.any() and invalidos == "error":
            raise ValueError("Las respuestas de encuesta deben estar entre 1 y 7.")

        datos["Valor"] = valores.mask(fuera_rango)
        datos = self._preparar_sentido(datos, invalidos)
        datos = self._preparar_categoria(datos)
        atributos_encuesta = self._extraer_atributos(datos, "Encuesta")
        matriz = self._pivotar(datos, tipo_fuente="Encuesta")

        return matriz, atributos_encuesta.reindex(matriz.columns)

    def _extraer_atributos_encuesta(self, datos: pd.DataFrame) -> pd.DataFrame:
        """Obtener los metadatos de las preguntas incluidas en la encuesta."""
        if datos.empty:
            return pd.DataFrame(
                columns=["Subsistema", "Sentido", "Categoría", "Descripción"],
                index=pd.Index([], dtype="string", name="Variable"),
            )

        registros: dict[str, dict[str, object]] = {}
        for pregunta in datos["Pregunta"].unique():
            atributos = self.padre.preguntas_indices.get(pregunta)
            if atributos is None:
                raise ValueError(f"Pregunta sin metadatos: {pregunta}.")

            subsistema = atributos.get("Subsistema")
            if not isinstance(subsistema, str) or not subsistema.strip():
                raise ValueError(f"Falta el subsistema de la pregunta {pregunta}.")

            registros[pregunta] = {**atributos, "Subsistema": subsistema.strip()}

        atributos_encuesta = self._normalizar_atributos(
            pd.DataFrame.from_dict(registros, orient="index")
        )
        return atributos_encuesta

    # =====================================================================================================
    # MATRICES COMPLETAS
    # =====================================================================================================

    def construir_matriz_datos(
        self,
        *,
        incluir_externos: bool,
        incluir_encuesta: bool,
        invalidos: TipoDatoInvalido,
    ) -> pd.DataFrame:
        """
        Concatenar las fuentes sobre la unión de unidades territoriales.

        Parameters
        ----------
        incluir_externos, incluir_encuesta : bool
            Fuentes a procesar. Permite usar solo datos externos o de encuesta.
        invalidos : {'error', 'faltante'}
            Política de conversión aplicada a las fuentes incluidas.

        Returns
        -------
        pandas.DataFrame
            Matriz sobre las unidades presentes en las fuentes seleccionadas.

            Las columnas están identificadas por (Subsistema, Fuente, Variable, Sentido, Categoría),
            y la matriz se ordena por subsistema, categoría, fuente y sentido.

            El registro JSON aporta metadatos sin agregar filas.
        """
        if not (incluir_externos or incluir_encuesta):
            raise ValueError("Debe incluirse al menos una fuente.")

        matrices: list[pd.DataFrame] = []
        atributos: list[pd.DataFrame] = []
        atributos_externos, atributos_encuesta = pd.DataFrame(), pd.DataFrame()

        if incluir_externos:
            matriz_externa, atributos_externos = self._procesar_fuente_externa(
                invalidos
            )
            matrices.append(matriz_externa)
            atributos.append(atributos_externos)

        if incluir_encuesta:
            matriz_encuesta, atributos_encuesta = self._procesar_fuente_encuesta(
                invalidos
            )
            matrices.append(matriz_encuesta)
            atributos.append(atributos_encuesta)

        matriz = pd.concat(matrices, axis=1)
        if matriz.empty:
            raise ValueError("Las fuentes seleccionadas no contienen observaciones.")

        matriz = matriz.sort_index(
            axis=1,
            level=["Subsistema", "Categoría", "Fuente", "Sentido"],
            sort_remaining=False,
            na_position="last",
        )
        metadatos = pd.concat(atributos).reindex(matriz.columns)

        # Reemplazamos el estado solo después de validar todas las fuentes
        self._restablecer_matrices()
        self._atributos_variables_externas = atributos_externos
        self._atributos_variables_encuesta = atributos_encuesta
        self.atributos = metadatos
        self.matriz_completa = matriz

        if incluir_externos:
            self.padre.hiperparametros.fuente_externa = invalidos

        if incluir_encuesta:
            self.padre.hiperparametros.fuente_encuesta = invalidos

        self.padre.hiperparametros.matriz = {
            "incluir_externos": incluir_externos,
            "incluir_encuesta": incluir_encuesta,
            "invalidos": invalidos,
        }
        return matriz.copy()

    def normalizar_matriz(
        self,
        *,
        limites: Mapping[Variable, tuple[float, float]] | None = None,
        constantes: Literal["excluir", "error"] = "excluir",
    ) -> pd.DataFrame:
        """
        Llevar cada indicador al intervalo [0, 100] con el sentido de su fuente.

        Parameters
        ----------
        limites : mapping, optional
            Límites de referencia por variable. Por defecto se usan los
            extremos observados. Los valores fuera de referencia se rechazan.
        constantes : {'excluir', 'error'}, default='excluir'
            Tratamiento de variables sin variación. Las totalmente ausentes
            se excluyen y se registran, sin imputar valores.

        Returns
        -------
        pandas.DataFrame
            Matriz normalizada con puntajes altos orientados a mejor condición.

        Notes
        -----
        - El nivel `Sentido` procede del CSV externo o del JSON de preguntas:
        'positivo' si un valor alto es mejor y 'negativo' en caso contrario.
        - Las variables sin sentido admitidas con `invalidos='faltante'` se
        excluyen con el motivo 'sin_sentido'. No se supone una orientación.
        """
        if self.matriz_completa is None:
            raise RuntimeError("Primero construya la matriz de datos.")

        if constantes not in ("excluir", "error"):
            raise ValueError("constantes debe ser 'excluir' o 'error'.")

        referencias = dict(limites or {})
        variables = [
            Variable.desde_tupla(clave) for clave in self.matriz_completa.columns
        ]

        desconocidas = referencias.keys() - set(variables)
        if desconocidas:
            raise ValueError(f"Variables desconocidas: {list(desconocidas)}.")

        columnas: dict[TuplaVariable, pd.Series] = {}  # Puntajes por variable
        registros: list[dict[str, str | float | None]] = []

        for variable in variables:
            puntajes, registro = self._normalizar_variable(
                variable, referencias, constantes
            )
            registros.append(registro)
            if puntajes is not None:
                columnas[variable.como_tupla()] = puntajes

        matriz = pd.DataFrame(columnas, index=self.matriz_completa.index)
        matriz.columns = pd.MultiIndex.from_tuples(
            list(columnas), names=NIVELES_VARIABLE
        )

        parametros = pd.DataFrame(registros)
        parametros.index = self.matriz_completa.columns

        self.matriz_completa_normalizada = matriz
        self.parametros_normalizacion = parametros
        self.padre._restablecer_desde("matriz")
        self.padre.hiperparametros.normalizacion = deepcopy(
            ParametrosNormalizacion(limites=limites, constantes=constantes)
        )

        return matriz.copy()

    def _normalizar_variable(
        self,
        variable: Variable,
        referencias: Mapping[Variable, tuple[float, float]],
        constantes: Literal["excluir", "error"],
    ) -> tuple[pd.Series | None, dict[str, str | float | None]]:
        """Normalizar un indicador y registrar límites, sentido y exclusiones."""
        if self.matriz_completa is None:
            raise RuntimeError("Primero construya la matriz de datos.")

        valores = self.matriz_completa[variable.como_tupla()]

        sentido = self._sentido_variable(variable)

        minimo, maximo = referencias.get(variable, (valores.min(), valores.max()))
        if variable in referencias and (
            not np.isfinite([minimo, maximo]).all() or maximo <= minimo
        ):
            raise ValueError(f"Límites de referencia inválidos para {variable}.")

        if ((valores < minimo) | (valores > maximo)).any():
            raise ValueError(f"Valores fuera de los límites de {variable}.")

        motivo = (
            "sin_sentido"
            if sentido is None and valores.notna().any()
            else self._motivo_exclusion(valores, minimo, maximo, constantes)
        )
        registro: dict[str, str | float | None] = {
            "minimo": minimo,
            "maximo": maximo,
            "sentido": sentido,
            "exclusion": motivo,
        }

        if motivo:
            return None, registro

        puntajes = 100.0 * (valores - minimo) / (maximo - minimo)
        orientados = 100.0 - puntajes if sentido == "negativo" else puntajes
        return orientados.clip(0, 100), registro

    def _sentido_variable(self, variable: Variable) -> Sentido | None:
        """Leer y validar el sentido declarado en el identificador de la fuente."""
        sentido = variable.sentido
        if pd.isna(sentido):
            return None

        orientacion = str(sentido).strip().lower()
        if orientacion not in ("positivo", "negativo"):
            raise ValueError(f"Sentido inválido para {variable}: {sentido!r}.")

        return cast(Sentido, orientacion)

    @staticmethod
    def _motivo_exclusion(
        valores: pd.Series,
        minimo: float,
        maximo: float,
        constantes: Literal["excluir", "error"],
    ) -> str:
        """Determinar si un indicador debe excluirse por falta de datos o variación."""
        if valores.notna().sum() == 0:
            return "sin_observaciones"

        if not np.isfinite([minimo, maximo]).all() or maximo < minimo:
            raise ValueError(
                "Los límites deben ser finitos y el máximo mayor que el mínimo."
            )

        if valores.nunique() <= 1 or maximo == minimo:
            if constantes == "error":
                raise ValueError(f"Variable sin variación: {valores.name}.")

            return "sin_variacion"

        return ""

    # =====================================================================================================
    # UTILIDADES
    # =====================================================================================================

    def obtener_subsistema(
        self, subsistema: str, *, normalizada: bool = True
    ) -> pd.DataFrame:
        """
        Obtener las columnas de un subsistema conservando sus identificadores.

        Parameters
        ----------
        subsistema : str
            Nombre del subsistema.
        normalizada : bool, default=True
            Seleccionar puntajes normalizados o datos en sus unidades originales.

        Returns
        -------
        pandas.DataFrame
            Copia de la submatriz solicitada.
        """
        matriz = (
            self.matriz_completa_normalizada if normalizada else self.matriz_completa
        )
        if matriz is None:
            raise RuntimeError("La matriz solicitada no está disponible.")

        if subsistema not in matriz.columns.get_level_values("Subsistema"):
            raise ValueError(f"Subsistema sin variables disponibles: {subsistema}.")

        submatriz = matriz.xs(subsistema, axis=1, level="Subsistema", drop_level=False)

        return cast(pd.DataFrame, submatriz).copy()

    @property
    def cobertura(self) -> pd.Series:
        """
        Fracción de comunas observadas por variable.

        Returns
        -------
        pandas.Series
            Cobertura entre cero y uno sobre la matriz sin normalizar.
        """
        if self.matriz_completa is None:
            raise RuntimeError("Primero construya la matriz de datos.")

        return self.matriz_completa.notna().mean().rename("Cobertura")
