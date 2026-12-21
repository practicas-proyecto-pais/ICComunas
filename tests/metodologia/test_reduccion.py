"""Construcción de matrices de asociación y selección explícita de indicadores."""

from dataclasses import replace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from sklearn.feature_selection import mutual_info_regression

from src import ICC
from src._constantes import NIVELES_VARIABLE
from src._tipos import TipoTratamientoReduccion, Variable
from tests.conftest import N_COMUNAS_2016


def test_matrices_de_asociacion_identifican_los_dos_ejes(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Distinguir metadatos de los ejes de columnas numéricas duplicadas."""
    normalizada_2016 = normalizada_2016.iloc[:, :5].copy()
    icc_2016.matriz.matriz_completa_normalizada = normalizada_2016

    correlacion = icc_2016.reduccion.analisis_correlacion(umbral=0.9)
    informacion = icc_2016.reduccion.analisis_informacion()

    matrices = (
        correlacion,
        informacion,
        icc_2016.reduccion.informacion_mutua,
        icc_2016.reduccion.informacion_normalizada,
    )

    for matriz in matrices:
        assert matriz is not None
        assert matriz.shape == (5, 5)
        assert isinstance(matriz.index, pd.MultiIndex)
        assert isinstance(matriz.columns, pd.MultiIndex)

        assert matriz.index.names == NIVELES_VARIABLE
        assert matriz.columns.names == NIVELES_VARIABLE
        assert not matriz.index.has_duplicates
        assert not matriz.columns.has_duplicates

        assert matriz.index.to_list() == normalizada_2016.columns.to_list()
        assert matriz.columns.to_list() == normalizada_2016.columns.to_list()
        assert all(pd.api.types.is_numeric_dtype(tipo) for tipo in matriz.dtypes)

        np.testing.assert_allclose(matriz, matriz.T)

    for tabla in (
        icc_2016.reduccion.pares_correlacion,
        icc_2016.reduccion.pares_informacion,
    ):
        assert not tabla.empty
        assert tabla["magnitud"].is_monotonic_decreasing

        np.testing.assert_allclose(tabla["magnitud"], tabla["valor"].abs())


def test_correlacion_coincide_con_la_definicion(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Contrastar los valores de 2016 con las fórmulas de la metodología."""
    valores = normalizada_2016.to_numpy(dtype=float)
    centrados = valores - valores.mean(axis=0)
    covarianza = centrados.T @ centrados / (len(valores) - 1)
    desviaciones = np.sqrt(np.diag(covarianza))
    esperada = covarianza / np.outer(desviaciones, desviaciones)

    correlacion = icc_2016.reduccion.analisis_correlacion(umbral=0.9)

    np.testing.assert_allclose(correlacion, esperada, atol=1e-12)


@pytest.mark.parametrize("n_neighbors", [1, 3])
def test_informacion_continua_y_escala_por_maximo(
    icc_2016: ICC,
    normalizada_2016: pd.DataFrame,
    n_neighbors: int,
) -> None:
    """Conservar decimales y contrastar nats y escala relativa con el estimador."""
    valores_a = np.linspace(0.1, 0.9, len(normalizada_2016))
    datos = pd.DataFrame(
        np.column_stack(
            (valores_a, valores_a**2, np.random.default_rng(8).random(len(valores_a)))
        ),
        index=normalizada_2016.index,
        columns=normalizada_2016.columns[:3],
    )
    icc_2016.matriz.matriz_completa_normalizada = datos

    esperada = np.full((3, 3), np.nan)

    for posicion_a, posicion_b in ((0, 1), (0, 2), (1, 2)):
        orden = sorted(
            (posicion_a, posicion_b),
            key=lambda posicion: tuple(str(campo) for campo in datos.columns[posicion]),
        )
        valores = datos.iloc[:, orden].to_numpy(dtype=float)
        valor = mutual_info_regression(
            valores[:, [0]],
            valores[:, 1],
            discrete_features=False,
            n_neighbors=n_neighbors,
            random_state=17,
        )[0]
        esperada[posicion_a, posicion_b] = esperada[posicion_b, posicion_a] = valor

    reduccion = icc_2016.reduccion
    resultado = reduccion.analisis_informacion(n_neighbors=n_neighbors, semilla=17)

    maximo = float(np.nanmax(esperada))

    assert esperada[0, 1] > 0
    assert np.nanmax(resultado) == pytest.approx(1.0)
    assert reduccion.informacion_mutua is not None

    np.testing.assert_allclose(reduccion.informacion_mutua, esperada)
    np.testing.assert_allclose(resultado, esperada / maximo)

    nats = reduccion.analisis_informacion(
        n_neighbors=n_neighbors,
        semilla=17,
        normalizar=False,
        umbral=maximo / 2,
    )

    np.testing.assert_allclose(nats, esperada)

    assert (reduccion.pares_informacion["valor"] >= maximo / 2).all()

    pd.testing.assert_frame_equal(icc_2016.matriz.matriz_completa_normalizada, datos)


def test_informacion_cero_no_divide_por_cero(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conservar ceros estimados y NaN de la diagonal sin producir candidatos altos."""

    def estimar_cero(*argumentos: object, **opciones: object) -> NDArray[np.float64]:
        """Simular una estimación de información mutua nula para todos los pares."""
        return np.array([0.0])

    icc_2016.matriz.matriz_completa_normalizada = normalizada_2016.iloc[:, :3].copy()
    monkeypatch.setattr("src.reduccion.mutual_info_regression", estimar_cero)

    reduccion = icc_2016.reduccion
    resultado = reduccion.analisis_informacion(semilla=None, umbral=0.9)

    assert reduccion.pares_informacion.empty
    assert np.isnan(np.diag(resultado)).all()

    np.testing.assert_array_equal(resultado.to_numpy()[~np.eye(3, dtype=bool)], 0.0)


@pytest.mark.parametrize("observaciones", [3, 4])
def test_vecinos_exigen_muestra_suficiente_y_variacion_por_par(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, observaciones: int
) -> None:
    """Omitir pares constantes y exigir k+1 datos comunes aunque el mínimo sea menor."""
    datos = pd.DataFrame(
        np.column_stack((np.arange(6.0), np.arange(6.0), np.ones(6))),
        index=normalizada_2016.index[:6],
        columns=normalizada_2016.columns[:3],
    )
    datos.iloc[observaciones:, 1] = np.nan
    icc_2016.matriz.matriz_completa_normalizada = datos

    reduccion = icc_2016.reduccion
    resultado = reduccion.analisis_informacion(n_neighbors=3, min_observaciones=2)

    assert resultado.iloc[:, 2].isna().all()

    if observaciones == 3:
        assert resultado.isna().all().all()
        assert reduccion.pares_informacion.empty
    else:
        assert np.isfinite(cast(float, resultado.iat[0, 1]))
        assert reduccion.pares_informacion["observaciones"].to_list() == [observaciones]


def test_informacion_con_una_variable_no_estima_autodependencia(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Excluir la diagonal del máximo incluso si no existen pares distintos."""
    icc_2016.matriz.matriz_completa_normalizada = normalizada_2016.iloc[:, :1].copy()

    reduccion = icc_2016.reduccion
    resultado = reduccion.analisis_informacion()

    assert resultado.isna().all().all()
    assert reduccion.pares_informacion.empty


def test_informacion_reproducible_con_empates_y_columnas_reordenadas(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Mantener estimaciones por identificador al repetir o invertir los ejes."""
    datos = normalizada_2016.iloc[:, :3].round(0)
    icc_2016.matriz.matriz_completa_normalizada = datos

    reduccion = icc_2016.reduccion
    esperada = reduccion.analisis_informacion(semilla=17)

    pd.testing.assert_frame_equal(reduccion.analisis_informacion(semilla=17), esperada)

    icc_2016.matriz.matriz_completa_normalizada = datos.iloc[:, ::-1]
    invertida = reduccion.analisis_informacion(semilla=17)

    pd.testing.assert_frame_equal(invertida.iloc[::-1, ::-1], esperada)


@pytest.mark.parametrize("n_neighbors", [0, -1, True, 1.5])
def test_informacion_rechaza_vecinos_invalidos(
    icc_2016: ICC, n_neighbors: object
) -> None:
    """Validar vecinos antes de obtener datos o registrar hiperparámetros."""
    with pytest.raises(ValueError, match="n_neighbors"):
        icc_2016.reduccion.analisis_informacion(n_neighbors=cast(int, n_neighbors))

    assert icc_2016.hiperparametros.informacion is None


@pytest.mark.parametrize("semilla", [-1, 2**32, True, 1.5])
def test_informacion_rechaza_semillas_invalidas(icc_2016: ICC, semilla: object) -> None:
    """Rechazar semillas incompatibles con el generador del estimador."""
    with pytest.raises(ValueError, match="semilla"):
        icc_2016.reduccion.analisis_informacion(semilla=cast(int, semilla))

    assert icc_2016.hiperparametros.informacion is None


@pytest.mark.parametrize(
    "politica", ["incluir_incompletos", "excluir_incompletos", "exigir_completos"]
)
def test_ausencias_conservan_la_alineacion_y_los_conteos(
    icc_2016: ICC,
    normalizada_2016: pd.DataFrame,
    politica: TipoTratamientoReduccion,
) -> None:
    """Calcular cada asociación con las observaciones de la política elegida."""
    # Añadimos una tercera variable para distinguir muestras por par y filas completas
    datos = pd.DataFrame(
        [
            [0.0, 100.0, 0.0],
            [20.0, 80.0, 30.0],
            [40.0, 60.0, 10.0],
            [60.0, 40.0, 90.0],
            [80.0, np.nan, 50.0],
            [100.0, 0.0, np.nan],
        ],
        index=normalizada_2016.index[:6],
        columns=normalizada_2016.columns[:3],
    )
    icc_2016.matriz.matriz_completa_normalizada = datos

    reduccion = icc_2016.reduccion

    if politica == "exigir_completos":
        with pytest.raises(ValueError, match="Hay datos ausentes"):
            reduccion.analisis_correlacion(umbral=0.0, tipo_tratamiento=politica)

        with pytest.raises(ValueError, match="Hay datos ausentes"):
            reduccion.analisis_informacion(tipo_tratamiento=politica)

        assert icc_2016.hiperparametros.correlacion is None
        assert icc_2016.hiperparametros.informacion is None

        return

    correlacion = reduccion.analisis_correlacion(umbral=0.0, tipo_tratamiento=politica)
    reduccion.analisis_informacion(tipo_tratamiento=politica)

    muestra = datos.dropna() if politica == "excluir_incompletos" else datos

    for posicion_a, posicion_b in ((0, 1), (0, 2), (1, 2)):
        par = muestra.iloc[:, [posicion_a, posicion_b]].dropna()
        esperado = np.corrcoef(par.to_numpy().T)[0, 1]

        assert correlacion.iat[posicion_a, posicion_b] == pytest.approx(esperado)

    conteos = [4, 4, 4] if politica == "excluir_incompletos" else [4, 5, 5]

    for tabla in (reduccion.pares_correlacion, reduccion.pares_informacion):
        assert len(tabla) == 3
        assert sorted(tabla["observaciones"]) == conteos

    assert icc_2016.hiperparametros.correlacion is not None
    assert icc_2016.hiperparametros.informacion is not None
    assert icc_2016.hiperparametros.correlacion["tipo_tratamiento"] == politica
    assert icc_2016.hiperparametros.informacion["tipo_tratamiento"] == politica

    pd.testing.assert_frame_equal(
        reduccion.analisis_correlacion(umbral=0.0), datos.corr()
    )


@pytest.mark.parametrize("multiindice", [True, False])
def test_seleccion_acepta_identificadores_del_multiindex(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, multiindice: bool
) -> None:
    """Excluir identificadores como MultiIndex o lista sin alterar el orden restante."""
    identificadores = cast(pd.MultiIndex, normalizada_2016.columns[:2])
    resultado = icc_2016.reduccion.seleccion_variables(
        excluir=identificadores
        if multiindice
        else [Variable.desde_tupla(clave) for clave in identificadores]
    )

    pd.testing.assert_frame_equal(resultado, normalizada_2016.iloc[:, 2:])


@pytest.mark.parametrize("explicito", [False, True])
def test_seleccion_parte_del_total_y_sin_exclusiones_restablece_todo(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, explicito: bool
) -> None:
    """Reemplazar exclusiones y reproducir la selección completa al recalcular."""
    reduccion = icc_2016.reduccion
    columnas = normalizada_2016.columns

    assert isinstance(columnas, pd.MultiIndex)

    reduccion.seleccion_variables(excluir=columnas[:2])
    siguiente = reduccion.seleccion_variables(excluir=columnas[2:4])

    pd.testing.assert_frame_equal(
        siguiente, normalizada_2016.drop(columns=normalizada_2016.columns[2:4])
    )

    completa = (
        reduccion.seleccion_variables(excluir=[])
        if explicito
        else reduccion.seleccion_variables()
    )

    pd.testing.assert_frame_equal(completa, normalizada_2016)

    assert icc_2016.hiperparametros.seleccion == {"excluir": [] if explicito else None}

    icc_2016.recalcular()

    assert icc_2016.reduccion.matriz_seleccionada is not None

    pd.testing.assert_frame_equal(
        icc_2016.reduccion.matriz_seleccionada, normalizada_2016
    )


@pytest.mark.parametrize("invalida", ["repetida", "desconocida", "todas"])
def test_exclusiones_invalidas_conservan_la_seleccion_anterior(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, invalida: str
) -> None:
    """Rechazar exclusiones inválidas sin reemplazar resultados ni decisiones."""
    variables = [
        Variable.desde_tupla(clave) for clave in normalizada_2016.columns.to_list()
    ]
    reduccion = icc_2016.reduccion
    anterior = reduccion.seleccion_variables(excluir=variables[:1])

    exclusiones = variables.copy()
    if invalida == "repetida":
        exclusiones = [variables[0], variables[0]]
    elif invalida == "desconocida":
        exclusiones = [replace(variables[0], nombre="No existe")]

    with pytest.raises(ValueError):
        reduccion.seleccion_variables(excluir=exclusiones)

    assert reduccion.matriz_seleccionada is not None

    pd.testing.assert_frame_equal(reduccion.matriz_seleccionada, anterior)

    assert icc_2016.hiperparametros.seleccion == {"excluir": variables[:1]}


@pytest.mark.parametrize("tipo", ["tupla", "texto"])
def test_seleccion_rechaza_tipos_con_mensaje_explicito(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, tipo: str
) -> None:
    """Rechazar identificadores inválidos sin reemplazar la selección ni sus parámetros."""
    reduccion = icc_2016.reduccion
    anterior = reduccion.seleccion_variables(
        excluir=[Variable.desde_tupla(normalizada_2016.columns[0])]
    )

    parametros = icc_2016.hiperparametros.copiar()
    identificador = normalizada_2016.columns[0] if tipo == "tupla" else "Variable"

    with pytest.raises(
        TypeError, match=r"`excluir` debe contener instancias de Variable\."
    ):
        reduccion.seleccion_variables(excluir=cast(list[Variable], [identificador]))

    assert reduccion.matriz_seleccionada is not None

    pd.testing.assert_frame_equal(reduccion.matriz_seleccionada, anterior)

    assert icc_2016.hiperparametros == parametros


def test_incluir_incompletos_en_reduccion_y_recalculo(
    icc_2016: ICC,
) -> None:
    """Conservar ausencias al diagnosticar, seleccionar y repetir el pipeline."""
    externas = icc_2016.datos_externos
    encuesta = icc_2016.datos_encuesta
    icc_2016.datos_externos = externas.loc[
        externas["Variable"].isin(externas["Variable"].drop_duplicates().head(2))
    ].reset_index(drop=True)
    icc_2016.datos_encuesta = encuesta.loc[
        encuesta["Pregunta"].isin(encuesta["Pregunta"].drop_duplicates().head(3))
    ].reset_index(drop=True)
    icc_2016.datos_externos.loc[0, "Valor"] = None
    icc_2016.datos_encuesta.loc[0, "Valor"] = None

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    normalizada = icc_2016.matriz.normalizar_matriz()

    assert normalizada.isna().any().any()

    correlacion = icc_2016.reduccion.analisis_correlacion(umbral=0.9)
    informacion = icc_2016.reduccion.analisis_informacion(n_neighbors=3, semilla=17)

    seleccionada = icc_2016.reduccion.seleccion_variables(excluir=[])

    pd.testing.assert_frame_equal(seleccionada, normalizada)

    for tabla in (
        icc_2016.reduccion.pares_correlacion,
        icc_2016.reduccion.pares_informacion,
    ):
        assert not tabla.empty

        for par in tabla.itertuples(index=False):
            variable_a = cast(Variable, par.variable_a)
            variable_b = cast(Variable, par.variable_b)
            disponibles = (
                normalizada.loc[:, [variable_a.como_tupla(), variable_b.como_tupla()]]
                .notna()
                .all(axis=1)
            )

            assert par.observaciones == disponibles.sum()

    icc_2016.recalcular()

    reduccion = icc_2016.reduccion

    assert reduccion.matriz_correlacion is not None
    assert reduccion.informacion_normalizada is not None
    assert reduccion.matriz_seleccionada is not None

    pd.testing.assert_frame_equal(reduccion.matriz_correlacion, correlacion)
    pd.testing.assert_frame_equal(reduccion.informacion_normalizada, informacion)
    pd.testing.assert_frame_equal(reduccion.matriz_seleccionada, seleccionada)


def test_minimo_superior_a_la_muestra_no_confunde_tratamiento(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Devolver asociaciones no estimables si el mínimo supera las unidades de 2016."""
    normalizada_2016 = normalizada_2016.iloc[:, :5].copy()
    icc_2016.matriz.matriz_completa_normalizada = normalizada_2016

    correlacion = icc_2016.reduccion.analisis_correlacion(
        umbral=0.1, min_observaciones=32, tipo_tratamiento="incluir_incompletos"
    )
    informacion = icc_2016.reduccion.analisis_informacion(
        min_observaciones=32, tipo_tratamiento="incluir_incompletos"
    )

    assert correlacion.isna().all().all()
    assert informacion.isna().all().all()
    assert icc_2016.reduccion.pares_correlacion.empty
    assert icc_2016.reduccion.pares_informacion.empty


def _tabla_pares(normalizada: pd.DataFrame) -> pd.DataFrame:
    """Crear pares revisables con identificadores reales de las fuentes de 2016."""
    variables = [
        Variable.desde_tupla(clave) for clave in normalizada.columns[:3].to_list()
    ]

    return pd.DataFrame(
        {
            "variable_a": [variables[2], variables[1], variables[2]],
            "variable_b": [variables[0], variables[2], variables[1]],
            "valor": [-0.99, 0.97, 0.95],
            "magnitud": [0.99, 0.97, 0.95],
            "observaciones": [N_COMUNAS_2016, N_COMUNAS_2016, N_COMUNAS_2016],
        },
        index=[4, 8, 12],
    )


@pytest.mark.parametrize(
    "columnas,posiciones",
    [
        (("variable_a", "variable_b"), [2, 0, 1]),
        (("variable_a",), [2, 1]),
        (("variable_b",), [0, 2, 1]),
        (("variable_b", "variable_a"), [0, 2, 1]),
    ],
)
def test_extraer_variables_respeta_filas_columnas_y_elimina_repetidos(
    icc_2016: ICC,
    normalizada_2016: pd.DataFrame,
    columnas: tuple[str, ...],
    posiciones: list[int],
) -> None:
    """Extraer ambos extremos o uno solo sin decidir descartes ni modificar tablas."""
    tabla = _tabla_pares(normalizada_2016)
    original = tabla.copy(deep=True)
    variables = [Variable.desde_tupla(clave) for clave in normalizada_2016.columns]

    resultado = icc_2016.reduccion.extraer_variables(tabla, columnas=columnas)

    assert resultado == [variables[posicion] for posicion in posiciones]

    pd.testing.assert_frame_equal(tabla, original)

    assert icc_2016.reduccion.matriz_seleccionada is None
    assert icc_2016.hiperparametros.seleccion is None


@pytest.mark.parametrize("cantidad,posiciones", [(0, []), (1, [2, 0]), (8, [2, 0, 1])])
def test_extraer_variables_de_primeros_puestos_y_tabla_vacia(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, cantidad: int, posiciones: list[int]
) -> None:
    """Respetar head(N), índices no consecutivos y tablas sin filas."""
    tabla = _tabla_pares(normalizada_2016).head(cantidad)
    variables = [Variable.desde_tupla(clave) for clave in normalizada_2016.columns]

    assert icc_2016.reduccion.extraer_variables(tabla) == [
        variables[posicion] for posicion in posiciones
    ]


@pytest.mark.parametrize(
    "columnas", [(), ("variable_a", "desconocida"), ("variable_a", "variable_a")]
)
def test_extraer_variables_rechaza_columnas_invalidas(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, columnas: tuple[str, ...]
) -> None:
    """Detectar columnas ausentes, repetidas o una selección vacía."""
    with pytest.raises(ValueError, match="columnas"):
        icc_2016.reduccion.extraer_variables(
            _tabla_pares(normalizada_2016), columnas=columnas
        )


@pytest.mark.parametrize(
    "identificador",
    [None, "variable", ("s", "f", "v"), ("s", "f", 3, "positivo"), ("s", "f", "v", 3)],
)
def test_extraer_variables_rechaza_identificadores_incompletos(
    icc_2016: ICC, identificador: object
) -> None:
    """Rechazar identificadores que no puedan consumirse como Variable."""
    tabla = pd.DataFrame({"variable_a": [identificador]})

    with pytest.raises(ValueError, match="cinco atributos"):
        icc_2016.reduccion.extraer_variables(tabla, columnas=("variable_a",))


def test_extraer_variables_desde_filas_revisadas_y_recalcular(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Aplicar exclusiones revisadas y conservarlas al cambiar los diagnósticos."""
    reduccion = icc_2016.reduccion
    reduccion.analisis_correlacion(umbral=0.9)

    revisados = reduccion.pares_correlacion.head(2).iloc[:1]
    exclusiones = reduccion.extraer_variables(revisados, columnas=("variable_a",))

    assert exclusiones

    seleccionada = reduccion.seleccion_variables(excluir=exclusiones)

    pd.testing.assert_frame_equal(
        seleccionada,
        normalizada_2016.drop(
            columns=[variable.como_tupla() for variable in exclusiones]
        ),
    )

    assert icc_2016.hiperparametros.correlacion is not None

    icc_2016.hiperparametros.correlacion["umbral"] = 1.0

    icc_2016.recalcular()

    assert icc_2016.reduccion.matriz_seleccionada is not None

    pd.testing.assert_frame_equal(icc_2016.reduccion.matriz_seleccionada, seleccionada)
