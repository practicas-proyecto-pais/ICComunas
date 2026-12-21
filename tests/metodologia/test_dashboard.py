"""Verificar consultas comunales sin recalcular ni modificar el estudio existente."""

import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from src import ICC, ConfiguracionIndices


def test_dashboard_exige_indice_y_nombre_observado(icc_2016: ICC) -> None:
    """Rechazar consultas sin resultado previo o para comunas ajenas al estudio."""
    with pytest.raises(RuntimeError, match="índice global"):
        icc_2016.dashboard_comuna("Inexistente")

    icc_2016.calcular()
    with pytest.raises(KeyError):
        icc_2016.dashboard_comuna("Inexistente")


def test_dashboard_copia_datos_posiciones_y_ausencias(icc_2016: ICC) -> None:
    """Conservar las escalas originales y las posiciones con promedio para empates."""
    indice = icc_2016.calcular()
    comuna = indice.index[0]
    decisiones = icc_2016.hiperparametros.copiar()
    matriz = icc_2016.matriz.matriz_completa
    assert matriz is not None
    copia = matriz.copy()
    tablero = icc_2016.dashboard_comuna(comuna, graficar=True)
    resumen, variables, indices = (
        tablero["resumen"],
        tablero["variables"],
        tablero["indices"],
    )
    assert isinstance(resumen, pd.Series)
    assert isinstance(variables, pd.DataFrame) and isinstance(indices, pd.DataFrame)
    assert resumen["ICC"] == indice.at[comuna]
    assert (
        resumen["Posición"] == indice.rank(ascending=False, method="average").at[comuna]
    )
    pd.testing.assert_series_equal(
        variables["Valor original"], matriz.loc[comuna], check_names=False
    )
    assert indices.loc[("Global", "", ""), "Comunas con dato"] == indice.notna().sum()
    variables["Valor original"] = -999.0
    assert icc_2016.hiperparametros == decisiones
    pd.testing.assert_frame_equal(matriz, copia)
    assert "figura" in tablero
    assert isinstance(tablero["figura"], Figure)
    plt.close(tablero["figura"])
    assert icc_2016.indices.global_competitividad is not None
    icc_2016.indices.global_competitividad.at[comuna] = float("nan")
    sin_indice = icc_2016.dashboard_comuna(comuna)["resumen"]
    assert isinstance(sin_indice, pd.Series)
    assert pd.isna(sin_indice["ICC"]) and pd.isna(sin_indice["Posición"])


@pytest.mark.parametrize(
    "nivel", ["indice_global", "indices_subsistemas", "indices_categorias"]
)
def test_dashboard_separa_indices_con_nombres_y_metricas(
    icc_2016: ICC, nivel: str
) -> None:
    """Conservar las métricas originales y usar nombres propios de cada nivel."""
    indice = icc_2016.calcular()
    comuna = indice.index[0]
    subsistemas = icc_2016.indices.por_subsistema
    categorias = icc_2016.indices.por_categoria
    assert subsistemas is not None and categorias is not None

    fuentes = {
        "indice_global": (
            indice.to_frame("ICC"),
            icc_2016.indices.cobertura_global.to_frame("ICC"),
        ),
        "indices_subsistemas": (subsistemas, icc_2016.indices.cobertura_por_subsistema),
        "indices_categorias": (categorias, icc_2016.indices.cobertura_por_categoria),
    }
    tabla, cobertura = fuentes[nivel]
    esperado = pd.DataFrame(
        {
            "Puntaje": tabla.loc[comuna],
            "Posición": tabla.rank(ascending=False, method="average").loc[comuna],
            "Comunas con dato": tabla.notna().sum(),
            "Media comunal": tabla.mean(),
            "Cobertura": cobertura.loc[comuna],
        }
    )
    if nivel == "indice_global":
        esperado.index = pd.Index([comuna], name="Comuna")
    elif nivel == "indices_subsistemas":
        esperado.index.name = "Subsistema"

    tablero = icc_2016.dashboard_comuna(comuna)
    resultado = {
        "indice_global": tablero["indice_global"],
        "indices_subsistemas": tablero["indices_subsistemas"],
        "indices_categorias": tablero["indices_categorias"],
    }[nivel]

    pd.testing.assert_frame_equal(resultado, esperado, check_dtype=False)


def test_tablas_del_dashboard_son_copias_independientes(icc_2016: ICC) -> None:
    """Editar una tabla sin cambiar las otras ni los índices del estudio."""
    indice = icc_2016.calcular()
    comuna = indice.index[0]
    subsistemas = icc_2016.indices.por_subsistema
    categorias = icc_2016.indices.por_categoria
    assert subsistemas is not None and categorias is not None

    subsistemas_antes = subsistemas.copy(deep=True)
    categorias_antes = categorias.copy(deep=True)
    tablero = icc_2016.dashboard_comuna(comuna)
    conjunta = tablero["indices"].copy(deep=True)

    tablero["indice_global"].iloc[0, 0] = -999.0
    tablero["indices_subsistemas"].iloc[0, 0] = -999.0
    tablero["indices_categorias"].iloc[0, 0] = -999.0

    assert icc_2016.indices.global_competitividad is not None
    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, indice)
    pd.testing.assert_frame_equal(subsistemas, subsistemas_antes)
    pd.testing.assert_frame_equal(categorias, categorias_antes)
    pd.testing.assert_frame_equal(tablero["indices"], conjunta)


def test_dashboard_conserva_ausencias_y_denominadores_por_nivel(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Mostrar índices ausentes y contar observaciones propias de cada categoría."""
    datos = normalizada_2016.copy()
    datos.iloc[0, 0] = float("nan")
    datos.iloc[1, -1] = float("nan")
    indice = icc_2016.indices.calcular(
        ConfiguracionIndices(faltantes="propagar"), matriz=datos
    )

    tablero = icc_2016.dashboard_comuna(indice.index[0])
    global_comuna = tablero["indice_global"].iloc[0]

    assert pd.isna(global_comuna["Puntaje"]) and pd.isna(global_comuna["Posición"])
    assert global_comuna["Comunas con dato"] == indice.notna().sum()
    assert (
        tablero["indices_categorias"]["Comunas con dato"].max() > indice.notna().sum()
    )
    assert tablero["indices_categorias"]["Puntaje"].isna().any()


def test_dashboard_admite_niveles_intermedios_no_disponibles(icc_2016: ICC) -> None:
    """Entregar tablas vacías con sus niveles cuando solo está el resultado global."""
    indice = icc_2016.calcular()
    icc_2016.indices.por_subsistema = None
    icc_2016.indices.por_categoria = None

    tablero = icc_2016.dashboard_comuna(indice.index[0], graficar=True)

    assert len(tablero["indice_global"]) == 1

    assert tablero["indices_subsistemas"].empty
    assert tablero["indices_subsistemas"].index.name == "Subsistema"

    assert tablero["indices_categorias"].empty
    assert tablero["indices_categorias"].index.names == ["Subsistema", "Categoría"]

    assert "figura" not in tablero


@pytest.mark.parametrize("metodo", ["analisis_correlacion", "analisis_informacion"])
def test_diagnosticos_acotados_no_restringen_seleccion(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, metodo: str
) -> None:
    """Omitir columnas del diagnóstico conservando el total para futuras selecciones."""
    from src import Variable

    datos = normalizada_2016.iloc[:, :5]
    icc_2016.matriz.matriz_completa_normalizada = datos
    omitida = Variable.desde_tupla(datos.columns[0])
    opciones = {"umbral": 0.9} if metodo == "analisis_correlacion" else {}

    resultado = getattr(icc_2016.reduccion, metodo)(omitir=[omitida], **opciones)

    assert resultado.shape == (4, 4)
    assert omitida.como_tupla() not in resultado.columns

    seleccion = icc_2016.reduccion.seleccion_variables()
    pd.testing.assert_frame_equal(seleccion, datos)
