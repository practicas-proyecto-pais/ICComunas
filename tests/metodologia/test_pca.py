"""Escala nativa de Prince y estabilidad de los análisis derivados del PCA."""

from typing import Literal

import numpy as np
import pandas as pd
import prince
import pytest
from sklearn.decomposition import PCA as PCAReferencia

from src import ICC
from src._configuracion_indices import ConfiguracionIndices
from src._tipos import Variable
from src.indices import Indices


@pytest.fixture
def icc_con_grupos_desiguales(icc_2016: ICC, normalizada_2016: pd.DataFrame) -> ICC:
    """Ajustar seis indicadores de cinco categorías, repartidas en dos subsistemas."""
    variables = [
        Variable(
            "Economía",
            "Externa",
            "TASA PARTICIPACION",
            "positivo",
            "Mercado de Trabajo",
        ),
        Variable(
            "Economía",
            "Externa",
            "PROFESIONALES 2535",
            "positivo",
            "Mercado de Trabajo",
        ),
        Variable("Economía", "Externa", "INGRESOS", "positivo", "Productividad"),
        Variable("Economía", "Encuesta", "1", "positivo", "Dinámica Empresarial"),
        Variable("Sociedad", "Externa", "GINI", "negativo", "Movilidad Social"),
        Variable("Sociedad", "Encuesta", "28", "positivo", "Confianza"),
    ]
    datos = normalizada_2016.loc[:, [v.como_tupla() for v in variables]]

    icc_2016.pca.construir_pca(matriz=datos)

    icc_2016.indices.calcular(ConfiguracionIndices(faltantes="propagar"), matriz=datos)
    return icc_2016


@pytest.mark.parametrize("por_categoria", [False, True])
@pytest.mark.parametrize("nivel", ["subsistema", "categoria"])
def test_contribuciones_relativas_cuentan_las_columnas_del_ajuste(
    icc_con_grupos_desiguales: ICC,
    por_categoria: bool,
    nivel: Literal["subsistema", "categoria"],
) -> None:
    """Usar seis indicadores o cinco categorías, con grupos de tamaños conocidos."""
    pca = icc_con_grupos_desiguales.pca
    if por_categoria:
        pca = pca.construir_pca_por_categoria()

    cantidades: dict[str | tuple[str, str], int]
    if nivel == "subsistema":
        cantidades = {"Economía": 3 if por_categoria else 4, "Sociedad": 2}
    else:
        cantidades = {
            ("Economía", "Mercado de Trabajo"): 1 if por_categoria else 2,
            ("Economía", "Productividad"): 1,
            ("Economía", "Dinámica Empresarial"): 1,
            ("Sociedad", "Movilidad Social"): 1,
            ("Sociedad", "Confianza"): 1,
        }

    absolutas = pca.obtener_contribuciones(nivel=nivel)
    proporciones = pd.Series(cantidades, index=absolutas.index, dtype=float)
    proporciones /= 5 if por_categoria else 6
    modelo = pca.modelo

    relativas = pca.obtener_contribuciones_relativas(nivel=nivel)

    pd.testing.assert_frame_equal(relativas, absolutas.div(proporciones, axis=0))
    np.testing.assert_allclose(
        relativas.mul(proporciones, axis=0).sum(), 1.0, atol=1e-12
    )
    assert relativas.gt(1).any().any()

    assert pca.modelo is modelo
    pd.testing.assert_frame_equal(pca.obtener_contribuciones(nivel=nivel), absolutas)


def test_contribuciones_relativas_respetan_las_categorias_alternativas(
    icc_con_grupos_desiguales: ICC,
) -> None:
    """Contar una reasignación sin confundir categorías homónimas de subsistemas distintos."""
    pca = icc_con_grupos_desiguales.pca
    cargas = pca.cargas
    assert cargas is not None
    categorias = {Variable.desde_tupla(c): "Compartida" for c in cargas.index}

    absolutas = pca.obtener_contribuciones(nivel="categoria", categorias=categorias)
    proporciones = pd.Series(
        {("Economía", "Compartida"): 4 / 6, ("Sociedad", "Compartida"): 2 / 6},
        index=absolutas.index,
    )

    relativas = pca.obtener_contribuciones_relativas(
        nivel="categoria", categorias=categorias
    )

    assert len(relativas) == 2
    pd.testing.assert_frame_equal(relativas, absolutas.div(proporciones, axis=0))
    np.testing.assert_allclose(
        relativas.mul(proporciones, axis=0).sum(), 1.0, atol=1e-12
    )


@pytest.mark.parametrize("nivel", ["subsistema", "categoria"])
def test_contribuciones_relativas_requieren_un_ajuste(
    icc_2016: ICC, nivel: Literal["subsistema", "categoria"]
) -> None:
    """Exigir un PCA antes de consultar sus contribuciones relativas."""
    with pytest.raises(RuntimeError, match="Primero construya el PCA"):
        icc_2016.pca.obtener_contribuciones_relativas(nivel=nivel)


def test_contribuciones_relativas_rechazan_niveles_sin_agrupar(icc_2016: ICC) -> None:
    """Limitar el contraste relativo a subsistemas y categorías."""
    with pytest.raises(ValueError, match="nivel debe ser"):
        icc_2016.pca.obtener_contribuciones_relativas(nivel="variable")  # type: ignore[arg-type]


@pytest.fixture
def icc_con_categorias(icc_2016: ICC, normalizada_2016: pd.DataFrame) -> ICC:
    """Calcular categorías e indicadores con una comuna sin índice global."""
    datos = normalizada_2016.copy()
    datos.iloc[0, 0] = np.nan

    icc_2016.pca.construir_pca(matriz=datos, tipo_tratamiento="excluir_incompletos")

    icc_2016.indices.calcular(ConfiguracionIndices(faltantes="propagar"), matriz=datos)
    return icc_2016


def test_pca_por_categoria_coincide_con_la_covarianza(
    icc_con_categorias: ICC,
) -> None:
    """Contrastar espectro, corte, cargas y coordenadas con álgebra independiente."""
    categorias = icc_con_categorias.indices.por_categoria
    indice = icc_con_categorias.indices.global_competitividad
    assert categorias is not None and indice is not None
    datos = categorias.loc[indice.dropna().index]

    estandarizados = (datos - datos.mean()) / datos.std(ddof=0)
    covarianza = estandarizados.to_numpy().T @ estandarizados.to_numpy() / len(datos)
    autovalores, vectores = np.linalg.eigh(covarianza)
    positivas = autovalores[::-1] > 1e-9
    autovalores = autovalores[::-1][positivas]

    proporciones = autovalores / autovalores.sum()
    cantidad = int(np.searchsorted(proporciones.cumsum(), 0.9)) + 1
    coeficientes = vectores[:, ::-1][:, positivas][:, :cantidad]
    pivotes = np.argmax(np.abs(coeficientes), axis=0)
    coeficientes *= np.sign(coeficientes[pivotes, np.arange(cantidad)])

    resultado = icc_con_categorias.pca.construir_pca_por_categoria()

    assert resultado.modelo is not None and resultado.modelo.engine == "scipy"
    assert resultado.componentes is not None and resultado.cargas is not None
    assert resultado.desviaciones is not None
    assert (
        resultado.autovalores is not None and resultado.varianza_explicada is not None
    )
    assert resultado.varianza_acumulada is not None

    np.testing.assert_allclose(resultado.autovalores, autovalores, atol=1e-12)
    np.testing.assert_allclose(resultado.varianza_explicada, proporciones, atol=1e-12)
    np.testing.assert_allclose(
        resultado.varianza_acumulada, proporciones.cumsum(), atol=1e-12
    )
    np.testing.assert_allclose(resultado.desviaciones, datos.std(ddof=0), atol=1e-12)

    np.testing.assert_allclose(
        resultado.cargas, coeficientes * np.sqrt(autovalores[:cantidad]), atol=1e-12
    )
    np.testing.assert_allclose(
        resultado.componentes, estandarizados.to_numpy() @ coeficientes, atol=1e-12
    )

    pd.testing.assert_index_equal(resultado.cargas.index, categorias.columns)
    pd.testing.assert_index_equal(resultado.componentes.index, datos.index)
    assert resultado.unidades_excluidas == tuple(indice.index[indice.isna()])


def test_pca_por_categoria_reutiliza_las_consultas_y_preserva_el_estudio(
    icc_con_categorias: ICC,
) -> None:
    """Consultar y transformar categorías sin reemplazar el ajuste de indicadores."""
    icc = icc_con_categorias
    categorias = icc.indices.por_categoria
    indice = icc.indices.global_competitividad
    assert categorias is not None and indice is not None
    datos = categorias.loc[indice.dropna().index]

    modelo = icc.pca.modelo
    cargas = icc.pca.cargas
    pesos = icc.pca.obtener_pesos()

    hiperparametros = icc.hiperparametros.copiar()
    ejecucion = icc.ejecucion

    resultado = icc.pca.construir_pca_por_categoria()

    contribuciones = resultado.obtener_contribuciones(nivel="categoria")
    pd.testing.assert_frame_equal(
        contribuciones, resultado.obtener_contribuciones(nivel="variable")
    )
    np.testing.assert_allclose(contribuciones.sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(resultado.obtener_pesos().sum(), 1.0, atol=1e-12)

    pd.testing.assert_frame_equal(
        resultado.obtener_contribuciones(nivel="subsistema"),
        contribuciones.groupby(level="Subsistema", sort=False).sum(),
    )
    assert resultado.componentes is not None
    pd.testing.assert_frame_equal(
        resultado.transformar(datos.iloc[:, ::-1]), resultado.componentes
    )
    assert resultado.transformar(categorias).loc[indice.isna()].isna().all().all()

    assert resultado is not icc.pca and icc.pca.modelo is modelo
    assert icc.hiperparametros == hiperparametros and icc.ejecucion is ejecucion

    assert icc.pca.cargas is not None and cargas is not None
    pd.testing.assert_frame_equal(icc.pca.cargas, cargas)
    pd.testing.assert_series_equal(icc.pca.obtener_pesos(), pesos)

    assert icc.indices.por_categoria is not None
    assert icc.indices.global_competitividad is not None
    pd.testing.assert_frame_equal(icc.indices.por_categoria, categorias)
    pd.testing.assert_series_equal(icc.indices.global_competitividad, indice)


def test_pca_por_categoria_exige_indices_calculados(icc_2016: ICC) -> None:
    """Informar la dependencia de los puntajes del índice global."""
    with pytest.raises(RuntimeError, match="Primero calcule el índice global"):
        icc_2016.pca.construir_pca_por_categoria()


@pytest.mark.parametrize("varianza_minima", [-0.1, 1.1, np.nan])
def test_pca_por_categoria_rechaza_umbrales_invalidos(
    icc_2016: ICC, varianza_minima: float
) -> None:
    """Exigir un objetivo de varianza finito entre cero y uno."""
    with pytest.raises(ValueError, match="varianza_minima"):
        icc_2016.pca.construir_pca_por_categoria(varianza_minima=varianza_minima)


@pytest.mark.parametrize(
    "caso,mensaje",
    [
        ("constante", "Categorías sin variación"),
        ("incompleto", "ausencias"),
        ("una_comuna", "al menos dos"),
    ],
)
def test_pca_por_categoria_rechaza_insumos_insuficientes(
    icc_con_categorias: ICC, caso: str, mensaje: str
) -> None:
    """Rechazar categorías incompletas o constantes y ajustes con una sola comuna."""
    categorias = icc_con_categorias.indices.por_categoria
    indice = icc_con_categorias.indices.global_competitividad
    assert categorias is not None and indice is not None

    if caso == "constante":
        categorias.iloc[:, 0] = 50.0
    elif caso == "incompleto":
        categorias.loc[indice.dropna().index[0], categorias.columns[0]] = np.nan
    else:
        indice.loc[indice.dropna().index[1:]] = np.nan

    modelo = icc_con_categorias.pca.modelo
    with pytest.raises(ValueError, match=mensaje):
        icc_con_categorias.pca.construir_pca_por_categoria()

    assert icc_con_categorias.pca.modelo is modelo


def test_contribuciones_por_categoria_utilizan_el_multiindice(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Agrupar contribuciones por categoría sin requerir un diccionario adicional."""
    icc_2016.pca.construir_pca()

    variables = icc_2016.pca.obtener_contribuciones(nivel="variable")

    esperado = variables.groupby(level=["Subsistema", "Categoría"], sort=False).sum()

    resultado = icc_2016.pca.obtener_contribuciones(nivel="categoria")

    pd.testing.assert_frame_equal(resultado, esperado)
    np.testing.assert_allclose(resultado.sum(), 1.0)

    assert icc_2016.hiperparametros.contribuciones == {
        "nivel": "categoria",
        "categorias": None,
    }


def test_contribuciones_por_categoria_rechazan_asignaciones_pendientes(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """No perder silenciosamente contribuciones de variables sin categoría."""
    datos = normalizada_2016.copy()
    datos.columns = pd.MultiIndex.from_tuples(
        [(*clave[:4], None) for clave in datos.columns], names=datos.columns.names
    )

    icc_2016.pca.construir_pca(matriz=datos)

    with pytest.raises(ValueError, match="Complete Categoría"):
        icc_2016.pca.obtener_contribuciones(nivel="categoria")

    assert icc_2016.hiperparametros.contribuciones is None


@pytest.mark.parametrize("varianza_minima", [0.0, 0.5, 0.9, 1.0])
def test_prince_usa_divisor_n_y_conserva_la_seleccion_por_varianza(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, varianza_minima: float
) -> None:
    """Contrastar el ajuste con sklearn, conservando escala, signos y rango positivo."""
    estandarizada = normalizada_2016.sub(normalizada_2016.mean()).div(
        normalizada_2016.std(ddof=0)
    )

    referencia = PCAReferencia(svd_solver="full").fit(estandarizada.to_numpy())

    # Convertimos solo la referencia de sklearn para contrastarla con el divisor n
    espectro = (
        referencia.explained_variance_ * (len(estandarizada) - 1) / len(estandarizada)
    )
    tolerancia = np.finfo(float).eps * max(estandarizada.shape) * espectro.max()
    positivas = espectro > tolerancia
    autovalores = espectro[positivas]

    proporciones = autovalores / autovalores.sum()
    acumulada = np.minimum(proporciones.cumsum(), 1.0)
    acumulada[-1] = 1.0
    cantidad = min(
        int(np.searchsorted(acumulada, varianza_minima)) + 1, len(autovalores)
    )

    coeficientes = referencia.components_[positivas][:cantidad].T.copy()
    pivotes = np.argmax(np.abs(coeficientes), axis=0)
    signos = np.where(coeficientes[pivotes, np.arange(cantidad)] < 0, -1.0, 1.0)
    coeficientes *= signos

    pca = icc_2016.pca
    componentes = pca.construir_pca(varianza_minima=varianza_minima)

    assert isinstance(pca.modelo, prince.PCA)
    assert pca.modelo.engine == "scipy"
    assert pca.modelo.rescale_with_mean and pca.modelo.rescale_with_std

    assert pca.autovalores is not None and pca.varianza_explicada is not None
    assert pca.varianza_acumulada is not None and pca.coeficientes is not None
    assert pca.cargas is not None
    assert pca.desviaciones is not None

    np.testing.assert_allclose(
        pca.modelo.scaler_.transform(normalizada_2016.to_numpy()).std(axis=0),
        1.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pca.desviaciones, normalizada_2016.std(ddof=0), atol=1e-12
    )

    np.testing.assert_allclose(pca.autovalores, autovalores, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pca.varianza_explicada, proporciones, atol=1e-12)
    np.testing.assert_allclose(pca.varianza_acumulada, acumulada, atol=1e-12)

    np.testing.assert_allclose(pca.coeficientes, coeficientes, atol=1e-10)
    np.testing.assert_allclose(
        pca.cargas, coeficientes * np.sqrt(autovalores[:cantidad]), atol=1e-10
    )
    np.testing.assert_allclose(
        componentes, estandarizada.to_numpy() @ coeficientes, atol=1e-10
    )

    pd.testing.assert_index_equal(pca.coeficientes.index, normalizada_2016.columns)
    pd.testing.assert_index_equal(pca.cargas.index, normalizada_2016.columns)
    pd.testing.assert_index_equal(componentes.index, normalizada_2016.index)

    assert componentes.shape[1] == cantidad
    assert len(pca.autovalores) == len(normalizada_2016) - 1
    assert pca.autovalores.sum() == pytest.approx(normalizada_2016.shape[1])


def test_pesos_e_indices_se_conservan_respecto_a_la_convencion_muestral(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Cambiar la escala de las coordenadas sin alterar las ponderaciones ni el ICC."""
    muestral = normalizada_2016.sub(normalizada_2016.mean()).div(
        normalizada_2016.std(ddof=1)
    )
    referencia = PCAReferencia(svd_solver="full").fit(muestral.to_numpy())

    acumulada = referencia.explained_variance_ratio_.cumsum()
    cantidad = int(np.searchsorted(acumulada, 0.9)) + 1

    coeficientes = referencia.components_[:cantidad].T.copy()
    pivotes = np.argmax(np.abs(coeficientes), axis=0)
    signos = np.where(coeficientes[pivotes, np.arange(cantidad)] < 0, -1.0, 1.0)
    coeficientes *= signos

    proporciones = referencia.explained_variance_ratio_[:cantidad]
    pesos = pd.Series(
        coeficientes**2 @ proporciones / proporciones.sum(),
        index=normalizada_2016.columns,
    )

    categorias = {
        variable: "Categoría de prueba"
        for variable in map(Variable.desde_tupla, normalizada_2016.columns)
    }

    anterior = Indices(icc_2016).calcular(
        ConfiguracionIndices(
            categorias=categorias,
            pesos_variables={
                Variable.desde_tupla(clave): float(peso)
                for clave, peso in pesos.items()
            },
        )
    )

    componentes = icc_2016.pca.construir_pca()

    actual = icc_2016.indices.calcular(
        ConfiguracionIndices(categorias=categorias), metodo_pesos="pca"
    )

    np.testing.assert_allclose(icc_2016.pca.obtener_pesos(), pesos, atol=1e-12)
    pd.testing.assert_series_equal(actual, anterior, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        componentes,
        muestral.to_numpy()
        @ coeficientes
        * np.sqrt(len(muestral) / (len(muestral) - 1)),
        atol=1e-10,
    )


def test_prince_rechaza_constantes_antes_del_ajuste(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Conservar el rechazo de variables constantes al delegar la estandarización."""
    datos = normalizada_2016.iloc[:, :3].copy()
    datos.iloc[:, 0] = 50.0

    with pytest.raises(ValueError, match="Variables sin variación"):
        icc_2016.pca.construir_pca(matriz=datos)

    assert icc_2016.pca.modelo is None
    assert icc_2016.hiperparametros.pca is None


def test_consultar_propiedades_no_permite_modificar_el_ajuste(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Editar estadísticas consultadas sin alterar proyecciones ni ponderaciones."""
    pca = icc_2016.pca
    componentes = pca.construir_pca()
    pesos = pca.obtener_pesos()

    for atributo in (
        "medias",
        "desviaciones",
        "autovalores",
        "varianza_explicada",
        "varianza_acumulada",
        "coeficientes",
        "cargas",
    ):
        resultado = getattr(pca, atributo)

        assert resultado is not None

        esperado = resultado.copy(deep=True)
        resultado.iloc[0] = -100.0
        actual = getattr(pca, atributo)

        if isinstance(esperado, pd.Series):
            pd.testing.assert_series_equal(actual, esperado)
        else:
            pd.testing.assert_frame_equal(actual, esperado)

    contribuciones = pca.obtener_contribuciones(nivel="variable")
    esperadas = contribuciones.copy(deep=True)
    contribuciones.iloc[0] = -100.0

    pd.testing.assert_frame_equal(
        pca.obtener_contribuciones(nivel="variable"), esperadas
    )

    pd.testing.assert_frame_equal(pca.transformar(normalizada_2016), componentes)
    pd.testing.assert_series_equal(pca.obtener_pesos(), pesos)


def test_contribuciones_y_pesos_de_prince_conservan_la_ponderacion_del_icc(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Mantener contribuciones por variable y su promedio ponderado por varianza."""
    pca = icc_2016.pca
    pca.construir_pca()

    assert pca.coeficientes is not None and pca.varianza_explicada is not None

    esperadas = pca.coeficientes.pow(2)
    contribuciones = pca.obtener_contribuciones(nivel="variable")

    np.testing.assert_allclose(contribuciones, esperadas, atol=1e-12)
    np.testing.assert_allclose(contribuciones.sum(), 1.0, atol=1e-12)

    proporciones = pca.varianza_explicada.loc[esperadas.columns]
    pesos = esperadas.mul(proporciones).sum(axis=1) / proporciones.sum()

    pd.testing.assert_series_equal(pca.obtener_pesos(), pesos.rename("Peso PCA"))
    pd.testing.assert_index_equal(contribuciones.index, normalizada_2016.columns)

    por_subsistema = pca.obtener_contribuciones(nivel="subsistema")

    pd.testing.assert_frame_equal(
        por_subsistema, contribuciones.groupby(level="Subsistema", sort=False).sum()
    )


def test_transformar_con_prince_reordena_variables_y_conserva_ausencias(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Proyectar unidades nuevas sin reajustar medias, desviaciones ni componentes."""
    pca = icc_2016.pca
    ajuste = pca.construir_pca()

    assert pca.medias is not None and pca.desviaciones is not None
    assert pca.coeficientes is not None

    medias, desviaciones = pca.medias.copy(), pca.desviaciones.copy()
    modelo = pca.modelo

    pd.testing.assert_frame_equal(
        pca.transformar(normalizada_2016.iloc[:, ::-1]), ajuste
    )

    # Evaluamos otros valores y etiquetas para detectar un reajuste sobre las entradas nuevas
    evaluacion = normalizada_2016.iloc[:4].mul(0.5).add(10.0)
    evaluacion.index = pd.Index(["Nueva A", "Nueva B", "Nueva C", "Nueva D"])
    evaluacion.iloc[0, 0] = np.nan
    esperada = evaluacion.sub(medias).div(desviaciones).dot(pca.coeficientes)

    resultado = pca.transformar(evaluacion.iloc[:, ::-1])

    pd.testing.assert_frame_equal(resultado, esperada)

    assert resultado.iloc[0].isna().all()
    assert resultado.iloc[1:].notna().all().all()
    assert pca.modelo is modelo

    pd.testing.assert_series_equal(pca.medias, medias)
    pd.testing.assert_series_equal(pca.desviaciones, desviaciones)


@pytest.mark.parametrize("filas,columnas", [(2, 1), (2, 3), (27, 3)])
def test_prince_excluye_componentes_de_rango_nulo(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, filas: int, columnas: int
) -> None:
    """Retener solo una dirección cuando todas las variables son copias exactas."""
    datos = normalizada_2016.iloc[:filas, :columnas].copy()
    datos.iloc[:, :] = np.tile(np.linspace(0, 100, filas)[:, None], (1, columnas))

    pca = icc_2016.pca
    componentes = pca.construir_pca(matriz=datos, varianza_minima=1.0)

    assert pca.autovalores is not None and pca.varianza_acumulada is not None
    assert componentes.shape == (filas, 1)

    np.testing.assert_allclose(pca.autovalores, [columnas], atol=1e-12)
    np.testing.assert_allclose(pca.varianza_acumulada, [1.0], atol=1e-12)
    np.testing.assert_allclose(pca.obtener_pesos(), 1 / columnas, atol=1e-12)


def test_prince_aplica_la_politica_de_ausencias_y_registra_unidades_excluidas(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Ajustar con filas completas y permitir evaluar después todas las unidades."""
    datos = normalizada_2016.copy()
    datos.iloc[0, 0] = np.nan

    with pytest.raises(ValueError, match="Hay datos ausentes"):
        icc_2016.pca.construir_pca(matriz=datos)

    assert icc_2016.pca.modelo is None

    componentes = icc_2016.pca.construir_pca(
        matriz=datos, tipo_tratamiento="excluir_incompletos"
    )

    assert icc_2016.pca.unidades_excluidas == (datos.index[0],)

    pd.testing.assert_index_equal(componentes.index, datos.index[1:])

    assert icc_2016.pca.transformar(normalizada_2016).notna().all().all()
