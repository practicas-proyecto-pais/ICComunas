"""Agregación, cobertura conceptual y consistencia del estado de índices."""

from dataclasses import replace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from src import ICC
from src._configuracion_indices import ConfiguracionIndices
from src._tipos import TipoDatoInvalido, TipoTratamientoFaltantesIndices, Variable
from src.indices import Indices

VARIABLES: tuple[Variable, ...] = (
    Variable(
        "Economía", "Externa", "TASA PARTICIPACION", "positivo", "Mercado de Trabajo"
    ),
    Variable(
        "Economía", "Externa", "PROFESIONALES 2535", "positivo", "Mercado de Trabajo"
    ),
    Variable("Economía", "Encuesta", "1", "positivo", "Dinámica Empresarial"),
    Variable("Economía", "Externa", "INGRESOS", "positivo", "Productividad"),
    Variable("Economía", "Encuesta", "2", "positivo", "Dinámica Empresarial"),
    Variable("Sociedad", "Externa", "GINI", "negativo", "Movilidad Social"),
    Variable("Sociedad", "Encuesta", "28", "positivo", "Confianza"),
)
CATEGORIAS: dict[Variable, str] = dict(
    zip(VARIABLES, ("A", "A", "A", "B", "B", "C", "C"), strict=True)
)


@pytest.fixture
def datos_indices(normalizada_2016: pd.DataFrame) -> pd.DataFrame:
    """
    Preparar valores controlados conservando los identificadores de 2016.

    Returns
    -------
    pandas.DataFrame
        Tres unidades y siete variables de dos subsistemas.
    """
    datos = (
        normalizada_2016.loc[:, [variable.como_tupla() for variable in VARIABLES]]
        .iloc[:3]
        .copy()
    )
    datos.iloc[:, :] = np.array(
        [
            [0, 100, 20, 80, 40, 40, 60],
            [20, 80, 40, 60, 60, 60, 40],
            [100, 0, 80, 20, 0, 0, 100],
        ],
        dtype=float,
    )

    return datos


def test_pipeline_pondera_cada_nivel_sin_requerir_pca(
    icc_2016: ICC, datos_indices: pd.DataFrame
) -> None:
    """Contrastar fuentes, categorías, subsistemas e ICC con resultados manuales."""
    pesos = dict.fromkeys(VARIABLES, 1.0)
    pesos[VARIABLES[1]] = 3.0
    configuracion = ConfiguracionIndices(
        categorias=CATEGORIAS,
        pesos_variables=pesos,
        alpha={
            ("Economía", "A"): 0.25,
            ("Economía", "B"): 0.75,
            ("Sociedad", "C"): 0.5,
        },
        pesos_categorias={
            ("Economía", "A"): 1,
            ("Economía", "B"): 3,
            ("Sociedad", "C"): 1,
        },
        pesos_subsistemas={"Economía": 2, "Sociedad": 1},
    )

    resultado = icc_2016.indices.calcular(configuracion, matriz=datos_indices)

    indices = icc_2016.indices

    assert indices.por_fuente is not None and indices.por_categoria is not None
    assert (
        indices.por_subsistema is not None and indices.global_competitividad is not None
    )

    np.testing.assert_allclose(
        indices.por_fuente[("Economía", "A", "Externa")], [75, 65, 25]
    )

    np.testing.assert_allclose(
        indices.por_categoria[("Economía", "A")], [33.75, 46.25, 66.25]
    )
    np.testing.assert_allclose(indices.por_categoria[("Economía", "B")], [70, 60, 15])

    np.testing.assert_allclose(
        indices.por_subsistema["Economía"], [60.9375, 56.5625, 27.8125]
    )

    np.testing.assert_allclose(
        resultado, [57.291666666666664, 54.375, 35.208333333333336]
    )

    pd.testing.assert_series_equal(resultado, indices.global_competitividad)

    assert indices.cobertura_global.eq(1.0).all()
    assert icc_2016.pca.modelo is None


@pytest.mark.parametrize("causa", ["constante", "sin_observaciones", "sin_sentido"])
def test_categoria_completa_no_debe_desaparecer_al_normalizar(
    icc_2016: ICC, causa: str
) -> None:
    """Conservar una categoría sin puntajes cuando pierde todas sus variables."""
    datos = icc_2016.datos_externos
    filas_gini = datos["Variable"].eq("GINI")
    datos["Categoría"] = "Categoría de prueba"
    datos.loc[filas_gini, "Categoría"] = "Desigualdad de prueba"
    if causa == "sin_sentido":
        datos.loc[filas_gini, "Sentido"] = None
    else:
        datos.loc[filas_gini, "Valor"] = "0.4" if causa == "constante" else np.nan

    invalidos: TipoDatoInvalido = "faltante" if causa == "sin_sentido" else "error"

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos=invalidos
    )

    icc_2016.matriz.normalizar_matriz()

    categorias = icc_2016.indices.indice_categoria(faltantes="propagar")

    assert ("Sociedad", "Desigualdad de prueba") in categorias.columns
    assert categorias[("Sociedad", "Desigualdad de prueba")].isna().all()


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_fuente_con_peso_cero_no_debe_exigir_observaciones(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, alpha: float
) -> None:
    """Aceptar ausencias de encuesta cuando la categoría usa solo datos externos."""
    externa: tuple[str, str, str, str, str] = (
        "Economía",
        "Externa",
        "TASA PARTICIPACION",
        "positivo",
        "Mercado de Trabajo",
    )
    encuesta: tuple[str, str, str, str, str] = (
        "Economía",
        "Encuesta",
        "1",
        "positivo",
        "Dinámica Empresarial",
    )
    datos = normalizada_2016.loc[:, [externa, encuesta]].copy()
    sin_peso, con_peso = (encuesta, externa) if alpha == 1.0 else (externa, encuesta)
    datos.loc["Arica", sin_peso] = np.nan

    categorias = icc_2016.indices.indice_categoria(
        categorias={
            Variable.desde_tupla(externa): "Categoría de prueba",
            Variable.desde_tupla(encuesta): "Categoría de prueba",
        },
        alpha=alpha,
        faltantes="error",
        matriz=datos,
    )

    np.testing.assert_allclose(
        categorias[("Economía", "Categoría de prueba")], datos[con_peso]
    )


@pytest.mark.parametrize("nivel", ["categoria", "subsistema"])
def test_calculo_completo_no_exige_observaciones_de_grupos_con_peso_cero(
    icc_2016: ICC, datos_indices: pd.DataFrame, nivel: str
) -> None:
    """Aplicar la política de ausencias según el peso efectivo en el índice global."""
    configuracion = ConfiguracionIndices(
        categorias=CATEGORIAS,
        pesos_categorias=(
            {("Economía", "A"): 0, ("Economía", "B"): 1, ("Sociedad", "C"): 1}
            if nivel == "categoria"
            else None
        ),
        pesos_subsistemas={"Economía": 0, "Sociedad": 1}
        if nivel == "subsistema"
        else None,
        faltantes="error",
    )

    esperado = Indices(icc_2016).calcular(configuracion, matriz=datos_indices)

    datos = datos_indices.copy()
    posiciones = [
        numero
        for numero, variable in enumerate(VARIABLES)
        if (
            CATEGORIAS[variable] == "A"
            if nivel == "categoria"
            else variable.subsistema == "Economía"
        )
    ]
    datos.iloc[0, posiciones] = np.nan

    resultado = icc_2016.indices.calcular(configuracion, matriz=datos)

    pd.testing.assert_series_equal(resultado, esperado)


def test_calculo_fallido_conserva_resultados_y_decisiones_anteriores(
    icc_2016: ICC, datos_indices: pd.DataFrame
) -> None:
    """No reemplazar un índice válido por resultados parciales de una solicitud inválida."""
    configuracion = ConfiguracionIndices(categorias=CATEGORIAS)

    esperado = icc_2016.indices.calcular(configuracion, matriz=datos_indices)

    categorias = cast(pd.DataFrame, icc_2016.indices.por_categoria).copy()
    anterior = icc_2016.hiperparametros.copiar()

    with pytest.raises(ValueError, match="pesos"):
        icc_2016.indices.calcular(
            replace(configuracion, pesos_subsistemas={"Economía": 0, "Sociedad": 0}),
            matriz=datos_indices,
        )

    resultado = icc_2016.indices.global_competitividad
    por_categoria = icc_2016.indices.por_categoria

    assert resultado is not None and por_categoria is not None

    pd.testing.assert_series_equal(resultado, esperado)
    pd.testing.assert_frame_equal(por_categoria, categorias)

    assert icc_2016.hiperparametros.indices == anterior.indices
    assert icc_2016.ejecucion.nivel_indices == "global"


@pytest.mark.parametrize(
    ("cantidad", "categoria"),
    [(None, None), (1, None), (None, "   ")],
    ids=["todas_ausentes", "una_ausente", "todas_en_blanco"],
)
def test_indices_rechazan_categorias_incompletas(
    icc_2016: ICC,
    normalizada_2016: pd.DataFrame,
    cantidad: int | None,
    categoria: str | None,
) -> None:
    """Rechazar asignaciones incompletas sin registrar un cálculo parcial."""
    datos = normalizada_2016.copy()
    columnas = datos.columns.to_frame(index=False)
    columnas.loc[columnas.index[:cantidad], "Categoría"] = categoria
    datos.columns = pd.MultiIndex.from_frame(columnas)

    with pytest.raises(ValueError, match="Complete Categoría"):
        icc_2016.indices.calcular(matriz=datos)

    assert icc_2016.indices.global_competitividad is None
    assert icc_2016.hiperparametros.indices is None


@pytest.mark.parametrize("faltantes", ["propagar", "error"])
def test_ausencias_con_peso_positivo_respetan_la_politica_solicitada(
    icc_2016: ICC,
    datos_indices: pd.DataFrame,
    faltantes: TipoTratamientoFaltantesIndices,
) -> None:
    """Propagar o rechazar ausencias sin cambiar las ponderaciones originales."""
    datos = datos_indices.copy()
    datos.iloc[0, 0] = np.nan

    configuracion = ConfiguracionIndices(categorias=CATEGORIAS, faltantes=faltantes)

    if faltantes == "error":
        with pytest.raises(ValueError, match="no observados"):
            icc_2016.indices.calcular(configuracion, matriz=datos)

        assert icc_2016.indices.global_competitividad is None

        return

    resultado = icc_2016.indices.calcular(configuracion, matriz=datos)

    assert pd.isna(resultado.iloc[0])
    assert resultado.iloc[1:].notna().all()
    assert datos.isna().iat[0, 0]

    indices = icc_2016.indices

    assert indices.por_fuente is not None and indices.por_categoria is not None
    assert indices.por_subsistema is not None

    assert pd.isna(indices.por_fuente[("Economía", "A", "Externa")].iloc[0])
    assert pd.isna(indices.por_categoria[("Economía", "A")].iloc[0])
    assert pd.isna(indices.por_subsistema["Economía"].iloc[0])

    assert indices.cobertura_por_fuente[("Economía", "A", "Externa")].iloc[0] == 0.5
    assert indices.cobertura_por_categoria[("Economía", "A")].iloc[0] == 0.5
    assert indices.cobertura_por_subsistema["Economía"].iloc[0] == 0.5
    assert indices.cobertura_global.iloc[0] == 0.5

    assert indices.pesos_variables.at[VARIABLES[0].como_tupla()] == 0.5
    assert indices.pesos_variables.at[VARIABLES[1].como_tupla()] == 0.5


@pytest.mark.parametrize("modificar", [False, True])
def test_configuracion_rechaza_la_politica_retirada(modificar: bool) -> None:
    """Impedir la opción retirada al crear o variar decisiones de agregación."""
    politica = cast(TipoTratamientoFaltantesIndices, "renormalizar")

    with pytest.raises(ValueError, match="faltantes debe ser 'propagar' o 'error'"):
        if modificar:
            replace(ConfiguracionIndices(), faltantes=politica)
        else:
            ConfiguracionIndices(faltantes=politica)


def test_politica_retirada_en_categoria_no_modifica_el_analisis(
    icc_2016: ICC, datos_indices: pd.DataFrame
) -> None:
    """Rechazar la opción retirada y conservar resultados, entradas y decisiones."""
    configuracion = ConfiguracionIndices(categorias=CATEGORIAS)

    icc_2016.indices.calcular(configuracion, matriz=datos_indices)

    indices = icc_2016.indices
    anterior = indices.global_competitividad
    categorias = indices.por_categoria

    decisiones = icc_2016.hiperparametros.indices
    entrada = icc_2016.ejecucion.matriz_indices

    politica = cast(TipoTratamientoFaltantesIndices, "renormalizar")

    with pytest.raises(ValueError, match="faltantes debe ser 'propagar' o 'error'"):
        indices.indice_categoria(
            categorias=CATEGORIAS, faltantes=politica, matriz=datos_indices
        )

    assert indices.global_competitividad is anterior
    assert indices.por_categoria is categorias
    assert icc_2016.hiperparametros.indices is decisiones
    assert icc_2016.ejecucion.matriz_indices is entrada
    assert icc_2016.ejecucion.nivel_indices == "global"


def test_fila_sin_observaciones_conserva_indices_ausentes_y_cobertura_cero(
    icc_2016: ICC, datos_indices: pd.DataFrame
) -> None:
    """Evitar que una fila sin datos se convierta en un índice de valor cero."""
    datos = datos_indices.copy()
    datos.iloc[0, :] = np.nan

    resultado = icc_2016.indices.calcular(
        ConfiguracionIndices(categorias=CATEGORIAS), matriz=datos
    )

    indices = icc_2016.indices

    assert indices.por_fuente is not None and indices.por_categoria is not None
    assert indices.por_subsistema is not None

    assert indices.por_fuente.iloc[0].isna().all()
    assert indices.por_categoria.iloc[0].isna().all()
    assert indices.por_subsistema.iloc[0].isna().all()

    assert pd.isna(resultado.iloc[0])
    assert resultado.iloc[1:].notna().all()

    assert indices.cobertura_por_fuente.iloc[0].eq(0.0).all()
    assert indices.cobertura_por_categoria.iloc[0].eq(0.0).all()
    assert indices.cobertura_por_subsistema.iloc[0].eq(0.0).all()
    assert indices.cobertura_global.iloc[0] == 0.0


def test_variable_sin_peso_no_exige_observaciones(
    icc_2016: ICC, datos_indices: pd.DataFrame
) -> None:
    """Excluir valores ausentes cuyo peso dentro de la fuente es cero."""
    pesos = dict.fromkeys(VARIABLES, 1.0)
    pesos[VARIABLES[0]] = 0.0
    configuracion = ConfiguracionIndices(
        categorias=CATEGORIAS, pesos_variables=pesos, faltantes="error"
    )

    esperado = Indices(icc_2016).calcular(configuracion, matriz=datos_indices)

    datos = datos_indices.copy()
    datos.iloc[0, 0] = np.nan

    resultado = icc_2016.indices.calcular(configuracion, matriz=datos)

    pd.testing.assert_series_equal(resultado, esperado)


@pytest.mark.parametrize("fuente,alpha", [("Externa", 0.0), ("Encuesta", 1.0)])
def test_categoria_con_una_fuente_no_aplica_alpha(
    icc_2016: ICC, datos_indices: pd.DataFrame, fuente: str, alpha: float
) -> None:
    """Usar la fuente disponible aunque alpha asigne cero a su tipo."""
    variables = [variable for variable in VARIABLES[:3] if variable.fuente == fuente]
    datos = datos_indices.loc[:, [variable.como_tupla() for variable in variables]]

    resultado = icc_2016.indices.indice_categoria(
        categorias={variable: "A" for variable in variables},
        alpha=alpha,
        matriz=datos,
    )

    np.testing.assert_allclose(resultado[("Economía", "A")], datos.mean(axis=1))

    assert icc_2016.indices.cobertura_por_categoria.eq(1.0).all().all()


def test_categoria_excluida_se_conserva_al_recalcular_y_remuestrear(
    icc_2016: ICC,
) -> None:
    """Mantener la cobertura conceptual en toda la jerarquía y en robustez."""
    datos = icc_2016.datos_externos
    filas_gini = datos["Variable"].eq("GINI")
    datos["Categoría"] = "Categoría de prueba"
    datos.loc[filas_gini, "Categoría"] = "Desigualdad de prueba"
    datos.loc[filas_gini, "Valor"] = "0.4"

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos="error"
    )

    icc_2016.matriz.normalizar_matriz()

    esperado = icc_2016.indices.calcular()

    assert (
        "Sociedad",
        "Desigualdad de prueba",
    ) in icc_2016.indices.cobertura_por_categoria

    assert icc_2016.indices.cobertura_global.eq(0.75).all()
    assert esperado.isna().all()

    icc_2016.recalcular()

    resultado = icc_2016.indices.global_competitividad

    assert resultado is not None

    pd.testing.assert_series_equal(resultado, esperado)

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=2, metodo_pesos="fijos", semilla=7
    )

    pd.testing.assert_series_equal(resumen["Media"], esperado, check_names=False)


def test_excluir_una_constante_no_invalida_su_categoria_si_quedan_indicadores(
    icc_2016: ICC,
) -> None:
    """Agregar los indicadores conservados sin exigir la constante descartada."""
    datos = icc_2016.datos_externos
    datos["Categoría"] = "Categoría de prueba"
    datos.loc[datos["Variable"].eq("TASA PARTICIPACION"), "Valor"] = "50"

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos="error"
    )

    normalizada = icc_2016.matriz.normalizar_matriz()

    resultado = icc_2016.indices.indice_categoria()

    economia = cast(
        pd.DataFrame, normalizada.xs("Economía", axis=1, level="Subsistema")
    )

    np.testing.assert_allclose(
        resultado[("Economía", "Categoría de prueba")], economia.mean(axis=1)
    )

    assert resultado[("Economía", "Categoría de prueba")].notna().all()


def test_exclusion_manual_no_reintroduce_la_categoria_descartada(
    icc_2016: ICC,
) -> None:
    """Distinguir la decisión explícita de selección de las pérdidas por normalización."""
    datos = icc_2016.datos_externos
    datos["Categoría"] = "Categoría de prueba"
    datos.loc[datos["Variable"].eq("GINI"), "Categoría"] = "Desigualdad de prueba"

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos="error"
    )

    icc_2016.matriz.normalizar_matriz()

    icc_2016.reduccion.seleccion_variables(
        excluir=[
            Variable("Sociedad", "Externa", "GINI", "negativo", "Desigualdad de prueba")
        ]
    )

    resultado = icc_2016.indices.indice_categoria()

    assert ("Sociedad", "Desigualdad de prueba") not in resultado.columns


def test_indices_con_pesos_pca_conservan_los_tres_niveles(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Comprobar la agregación de categorías y subsistemas tras ponderar con PCA."""
    seleccionada = icc_2016.reduccion.seleccion_variables()

    icc_2016.pca.construir_pca(
        matriz=seleccionada, tipo_tratamiento="excluir_incompletos"
    )

    indices = icc_2016.indices
    resultado = indices.calcular(ConfiguracionIndices(alpha=0.3), metodo_pesos="pca")

    assert indices.por_categoria is not None
    assert indices.por_subsistema is not None
    assert indices.global_competitividad is not None
    assert resultado.notna().all()
    pd.testing.assert_index_equal(resultado.index, normalizada_2016.index)

    subsistemas = indices.por_categoria.T.groupby(level="Subsistema").mean().T
    pd.testing.assert_frame_equal(indices.por_subsistema, subsistemas, check_like=True)
    pd.testing.assert_series_equal(resultado, subsistemas.mean(axis=1).rename("ICC"))
    pd.testing.assert_series_equal(resultado, indices.global_competitividad)


def test_indices_leen_categorias_del_multiindice_y_conservan_la_jerarquia(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Contrastar la agregación automática con medias calculadas por cada nivel."""
    matriz = normalizada_2016
    icc_2016.matriz.atributos = pd.DataFrame()

    fuentes = matriz.T.groupby(level=["Subsistema", "Categoría", "Fuente"]).mean()
    categorias = fuentes.groupby(level=["Subsistema", "Categoría"]).mean()
    subsistemas = categorias.groupby(level="Subsistema").mean().T
    esperado = subsistemas.mean(axis=1)

    resultado = icc_2016.indices.calcular()

    np.testing.assert_allclose(resultado, esperado)

    assert icc_2016.indices.por_subsistema is not None

    pd.testing.assert_frame_equal(
        icc_2016.indices.por_subsistema,
        subsistemas.loc[:, icc_2016.indices.por_subsistema.columns],
    )

    assert icc_2016.hiperparametros.indices is not None
    assert icc_2016.hiperparametros.indices.categorias is None

    pd.testing.assert_index_equal(resultado.index, matriz.index)

    icc_2016.recalcular()

    recalculado = icc_2016.indices.global_competitividad

    assert recalculado is not None

    pd.testing.assert_series_equal(recalculado, resultado)

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=2, metodo_pesos="fijos", semilla=7
    )

    np.testing.assert_allclose(resumen["Media"], resultado)
