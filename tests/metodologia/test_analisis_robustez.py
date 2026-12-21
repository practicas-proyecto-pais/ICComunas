"""Sensibilidad, reajuste bootstrap y aislamiento de los análisis de robustez."""

from dataclasses import replace
from typing import Literal, cast

import numpy as np
import pandas as pd
import pytest

from src import ICC
from src._configuracion_indices import ConfiguracionIndices
from src._tipos import Variable
from src.clustering import Clustering
from src.hiperparametros import Escenario, ParametrosBootstrap
from src.pca import PCA
from src.robustez import AnalisisRobustez

# isort: split


@pytest.mark.parametrize("analisis", ["sensibilidad", "bootstrap"])
def test_robustez_omite_clustering_sin_modificar_sus_resultados_ni_escenarios(
    icc_2016: ICC,
    datos_robustez: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    analisis: str,
) -> None:
    """Evaluar índices aunque un escenario contenga un corte de clustering inválido."""
    icc_2016.clustering.clustering_jerarquico(3, tipo_tratamiento="excluir_incompletos")

    clustering = icc_2016.clustering
    grupos, enlaces = clustering.grupos, clustering.enlaces
    parametros = icc_2016.hiperparametros.clustering
    indice = icc_2016.indices.global_competitividad

    assert indice is not None

    base = icc_2016.hiperparametros.copiar()
    alternativa = base.copiar()

    assert alternativa.clustering is not None

    alternativa.clustering["n_grupos"] = 999
    decisiones = alternativa.copiar()

    def impedir_clustering(*_argumentos: object, **_opciones: object) -> pd.Series:
        """Detectar cualquier reajuste de clustering durante los escenarios de robustez."""
        raise AssertionError("La robustez de índices no debe ajustar clustering")

    monkeypatch.setattr(Clustering, "clustering_jerarquico", impedir_clustering)

    if analisis == "sensibilidad":
        resultado = icc_2016.robustez.sensibilidad(
            {"base": base, "alternativa": alternativa}, referencia="base"
        )

        assert len(resultado) == 2 * len(datos_robustez)

        np.testing.assert_allclose(resultado.xs("base")["Índice"], indice)
        np.testing.assert_allclose(resultado.xs("alternativa")["Índice"], indice)
    else:
        resultado = icc_2016.robustez.bootstrapping(
            n_muestras=4, metodo_pesos="fijos", hiperparametros=alternativa
        )

        np.testing.assert_allclose(resultado["Media"], indice)

        assert icc_2016.ejecucion.escenario_bootstrap == decisiones

    assert alternativa == decisiones
    assert icc_2016.clustering is clustering
    assert clustering.grupos is grupos and clustering.enlaces is enlaces
    assert icc_2016.hiperparametros.clustering is parametros
    assert icc_2016.indices.global_competitividad is indice


@pytest.fixture
def datos_robustez(icc_2016: ICC, normalizada_2016: pd.DataFrame) -> pd.DataFrame:
    """Preparar cuatro variables de 2016 con una agregación verificable."""
    externas = normalizada_2016.columns[
        (normalizada_2016.columns.get_level_values("Subsistema") == "Economía")
        & (normalizada_2016.columns.get_level_values("Fuente") == "Externa")
    ][:2]
    encuestas = normalizada_2016.columns[
        (normalizada_2016.columns.get_level_values("Subsistema") == "Economía")
        & (normalizada_2016.columns.get_level_values("Fuente") == "Encuesta")
    ][:2]
    datos = normalizada_2016.loc[:, externas.append(encuestas)].copy()

    configuracion = ConfiguracionIndices(
        categorias={Variable.desde_tupla(clave): "Prueba" for clave in datos.columns},
        alpha=0.7,
    )

    icc_2016.indices.calcular(configuracion, matriz=datos)

    return datos


def test_diferencia_ranking_compara_solo_unidades_comunes(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """No atribuir cambios de posición a la ausencia de otra unidad territorial."""
    indices_referencia = normalizada_2016[
        ("Sociedad", "Externa", "GINI", "negativo", "Movilidad Social")
    ].copy()
    indices_parciales = indices_referencia.copy()
    unidad_ausente = str(indices_referencia.idxmax())
    indices_parciales.loc[unidad_ausente] = np.nan

    def escenario_referencia(_estudio: ICC) -> pd.Series:
        """Devolver los índices del escenario de referencia con todas sus unidades."""
        return indices_referencia.copy()

    def escenario_parcial(_estudio: ICC) -> pd.Series:
        """Devolver los índices del escenario con cobertura territorial parcial."""
        return indices_parciales.copy()

    resultado = icc_2016.robustez.sensibilidad(
        {"referencia": escenario_referencia, "parcial": escenario_parcial},
        referencia="referencia",
    )

    comparacion = cast(pd.DataFrame, resultado.xs("parcial", level="Configuración"))
    diferencias = comparacion["Diferencia ranking"].dropna()

    assert len(diferencias) == len(indices_referencia) - 1
    assert diferencias.eq(0.0).all()


def test_sensibilidad_usa_la_matriz_del_indice_y_pesos_por_fuente(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Comparar alpha sobre los puntajes que originaron el índice principal."""
    categorias = {
        Variable.desde_tupla(clave): "Prueba" for clave in datos_robustez.columns
    }
    base = icc_2016.indices.global_competitividad
    registro = icc_2016.hiperparametros.indices

    assert base is not None

    resultado = icc_2016.robustez.sensibilidad(
        {
            "base": ConfiguracionIndices(categorias=categorias, alpha=0.7),
            "encuesta": ConfiguracionIndices(categorias=categorias, alpha=0.0),
        },
        referencia="base",
    )

    esperado = datos_robustez.iloc[:, 2:].mean(axis=1)

    np.testing.assert_allclose(resultado.xs("encuesta")["Índice"], esperado)
    np.testing.assert_allclose(resultado.xs("base")["Índice"], base)
    np.testing.assert_allclose(
        resultado.xs("encuesta")["Diferencia índice"], esperado - base
    )

    assert icc_2016.indices.global_competitividad is base
    assert icc_2016.hiperparametros.indices is registro

    resultado.iloc[0, 0] = -1.0

    assert icc_2016.robustez.resultados_sensibilidad.iloc[:, 0].ge(0).iloc[0]


def test_sensibilidad_recalcula_normalizacion_y_seleccion_sin_modificar_el_principal(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Contrastar un escenario completo con agregaciones calculadas independientemente."""
    base_indice = icc_2016.indices.calcular()

    icc_2016.pca.construir_pca(varianza_minima=0.9)
    modelo_principal = icc_2016.pca.modelo
    base = icc_2016.hiperparametros.copiar()
    alternativa = base.copiar()

    assert alternativa.normalizacion is not None

    alternativa.normalizacion["limites"] = None
    excluida = Variable.desde_tupla(normalizada_2016.columns[0])
    alternativa.seleccion = {"excluir": [excluida]}

    original = icc_2016.matriz.matriz_completa

    assert original is not None

    variables = original.loc[:, original.nunique().gt(1)]
    esperada = 100 * (variables - variables.min()) / (variables.max() - variables.min())
    negativas = esperada.columns.get_level_values("Sentido") == "negativo"
    esperada.loc[:, negativas] = 100 - esperada.loc[:, negativas]
    esperada = esperada.drop(columns=[excluida.como_tupla()])

    fuentes = esperada.T.groupby(level=["Subsistema", "Categoría", "Fuente"]).mean()
    categorias = fuentes.groupby(level=["Subsistema", "Categoría"]).mean()
    esperado = categorias.groupby(level="Subsistema").mean().mean(axis=0)

    pca_alternativa = base.copiar()
    assert pca_alternativa.pca is not None
    pca_alternativa.pca["varianza_minima"] = 0.5
    pca_alternativa.metodo_pesos_indices = "pca"

    resultado = icc_2016.robustez.sensibilidad(
        {"base": base, "alternativa": alternativa, "pca_alternativa": pca_alternativa},
        referencia="base",
    )

    np.testing.assert_allclose(resultado.xs("alternativa")["Índice"], esperado)
    np.testing.assert_allclose(resultado.xs("base")["Índice"], base_indice)

    assert icc_2016.matriz.matriz_completa is original
    assert icc_2016.reduccion.matriz_seleccionada is None
    assert icc_2016.hiperparametros.seleccion is None
    assert icc_2016.pca.modelo is modelo_principal
    assert icc_2016.hiperparametros.pca == base.pca
    assert resultado.xs("pca_alternativa")["Diferencia índice"].abs().max() > 0
    assert alternativa.seleccion == {"excluir": [excluida]}


def test_sensibilidad_distingue_empates_cambios_y_ausencias(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Comparar cada alternativa con la referencia usando su intersección observada."""
    base = pd.Series(np.nan, index=datos_robustez.index)
    base.iloc[:3] = pd.Series([90.0, 90.0, 20.0])
    alternativa = pd.Series(np.nan, index=datos_robustez.index)
    alternativa.iloc[[0, 1, 3]] = pd.Series([30.0, 80.0, 100.0])

    def referencia(_estudio: ICC) -> pd.Series:
        """Devolver los índices de referencia usados para comparar rankings y ausencias."""
        return base.copy()

    def cambio(_estudio: ICC) -> pd.Series:
        """Devolver el escenario alternativo con cambios y ausencias definidos por la prueba."""
        return alternativa.copy()

    resultado = icc_2016.robustez.sensibilidad(
        {"base": referencia, "cambio": cambio}, referencia="base"
    ).xs("cambio")

    np.testing.assert_allclose(
        resultado["Ranking"].iloc[:4], [3, 2, np.nan, 1], equal_nan=True
    )
    np.testing.assert_allclose(
        resultado["Diferencia ranking"].iloc[:4],
        [0.5, -0.5, np.nan, np.nan],
        equal_nan=True,
    )

    assert resultado["Diferencia ranking"].iloc[4:].isna().all()


def test_sensibilidad_alinea_unidades_y_admite_escenarios_sin_observaciones(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Alinear las etiquetas sin inventar diferencias donde no hay datos comunes."""

    def base(_estudio: ICC) -> pd.Series:
        """Devolver los índices de referencia en el orden territorial original."""
        return datos_robustez.iloc[:, 0].copy()

    def invertida(_estudio: ICC) -> pd.Series:
        """Devolver los mismos índices en orden inverso para comprobar su alineación."""
        return base(_estudio).iloc[::-1]

    def sin_observaciones(_estudio: ICC) -> pd.Series:
        """Representar un escenario sin índices observados para ninguna unidad."""
        return pd.Series(np.nan, index=datos_robustez.index)

    resultado = icc_2016.robustez.sensibilidad(
        {"base": base, "invertida": invertida, "ausente": sin_observaciones},
        referencia="base",
    )

    assert resultado.xs("invertida")["Diferencia ranking"].eq(0).all()
    assert resultado.xs("invertida")["Diferencia índice"].eq(0).all()
    assert resultado.xs("ausente").isna().all().all()

    pd.testing.assert_index_equal(resultado.xs("invertida").index, datos_robustez.index)


@pytest.mark.parametrize("caso", ["una", "referencia_ausente", "nombre_vacio", "tipo"])
def test_sensibilidad_valida_los_escenarios_antes_de_registrarlos(
    icc_2016: ICC, datos_robustez: pd.DataFrame, caso: str
) -> None:
    """Rechazar nombres, referencias y configuraciones que no definen una comparación."""
    configuracion = icc_2016.indices.configuracion

    assert configuracion is not None

    escenarios: dict[str, Escenario] = {"base": configuracion, "otra": configuracion}
    if caso == "una":
        escenarios.pop("otra")
    elif caso == "referencia_ausente":
        escenarios["distinta"] = escenarios.pop("base")
    elif caso == "nombre_vacio":
        escenarios[" "] = escenarios.pop("otra")
    else:
        escenarios["otra"] = cast(Escenario, object())

    with pytest.raises((ValueError, TypeError)):
        icc_2016.robustez.sensibilidad(escenarios, referencia="base")

    assert icc_2016.robustez.resultados_sensibilidad.empty
    assert icc_2016.hiperparametros.sensibilidad is None


@pytest.mark.parametrize(
    "caso",
    [
        "ausente",
        "duplicada",
        "extra",
        "infinito",
        "negativo",
        "superior",
        "texto",
        "tipo",
    ],
)
def test_sensibilidad_rechaza_evaluaciones_invalidas_sin_reemplazar_resultados(
    icc_2016: ICC, datos_robustez: pd.DataFrame, caso: str
) -> None:
    """Validar unidades, tipo y rango de los índices antes de confirmar un escenario."""

    def base(_estudio: ICC) -> pd.Series:
        """Devolver una evaluación válida antes de introducir el caso inválido."""
        return datos_robustez.iloc[:, 0].copy()

    def invalida(_estudio: ICC) -> pd.Series:
        """Producir el error de identidad, tipo o rango indicado por el caso de prueba."""
        resultado = base(_estudio)
        if caso == "ausente":
            return resultado.iloc[1:]

        if caso == "duplicada":
            return pd.concat([resultado, resultado.iloc[:1]])

        if caso == "extra":
            return pd.concat([resultado, pd.Series([1.0], index=["Otra unidad"])])

        if caso == "texto":
            return pd.Series("inválido", index=resultado.index)

        if caso == "tipo":
            return cast(pd.Series, resultado.to_frame())

        resultado.iloc[0] = {"infinito": np.inf, "negativo": -1, "superior": 101}[caso]

        return resultado

    robustez = icc_2016.robustez

    robustez.sensibilidad({"base": base, "igual": base}, referencia="base")

    anterior = robustez.resultados_sensibilidad
    registro = icc_2016.hiperparametros.sensibilidad

    with pytest.raises((TypeError, ValueError)):
        robustez.sensibilidad({"base": base, "inválida": invalida}, referencia="base")

    assert robustez.resultados_sensibilidad is anterior
    assert icc_2016.hiperparametros.sensibilidad is registro


def test_bootstrap_fijo_reproduce_el_indice_y_sus_posiciones(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Mantener puntajes e índices originales al fijar todos los parámetros."""
    esperado = icc_2016.indices.global_competitividad

    assert esperado is not None

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=5, metodo_pesos="fijos", semilla=37
    )

    robustez = icc_2016.robustez

    posiciones = np.random.default_rng(37).integers(
        0, len(datos_robustez), size=(5, len(datos_robustez))
    )

    np.testing.assert_array_equal(robustez.posiciones_remuestreo, posiciones.T)

    assert robustez.unidades_ajuste == tuple(datos_robustez.index)

    np.testing.assert_allclose(
        robustez.indices_bootstrap, np.repeat(esperado.to_numpy()[:, None], 5, axis=1)
    )
    np.testing.assert_allclose(resumen["Media"], esperado)
    np.testing.assert_allclose(resumen["Desviación estándar"], 0, atol=1e-12)
    np.testing.assert_allclose(resumen["Inferior"], esperado)
    np.testing.assert_allclose(resumen["Superior"], esperado)

    repetido = robustez.bootstrapping(n_muestras=5, metodo_pesos="fijos", semilla=37)

    pd.testing.assert_frame_equal(resumen, repetido)


def test_bootstrap_pca_reajusta_pesos_y_evalua_las_unidades_originales(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Verificar cada remuestra mediante SVD y la combinación explícita de fuentes."""
    indice = icc_2016.indices.global_competitividad
    registro = icc_2016.hiperparametros.indices

    icc_2016.robustez.bootstrapping(n_muestras=4, semilla=23, varianza_minima=0.8)

    robustez = icc_2016.robustez

    original = datos_robustez.to_numpy()

    for etiqueta, posiciones in robustez.posiciones_remuestreo.items():
        muestra = original[posiciones.to_numpy(dtype=int)]
        estandarizada = (muestra - muestra.mean(axis=0)) / muestra.std(axis=0, ddof=0)

        _, singulares, vectores = np.linalg.svd(estandarizada, full_matrices=False)
        autovalores = singulares**2 / len(muestra)
        cantidad = np.searchsorted(np.cumsum(autovalores / autovalores.sum()), 0.8) + 1

        pesos = vectores[:cantidad] ** 2
        pesos = pesos.T @ autovalores[:cantidad] / autovalores[:cantidad].sum()

        esperado = 0.7 * (original[:, :2] @ pesos[:2] / pesos[:2].sum())
        esperado += 0.3 * (original[:, 2:] @ pesos[2:] / pesos[2:].sum())
        efectivos = np.r_[pesos[:2] / pesos[:2].sum(), pesos[2:] / pesos[2:].sum()]

        np.testing.assert_allclose(robustez.indices_bootstrap[etiqueta], esperado)

        np.testing.assert_allclose(robustez.pesos_bootstrap[etiqueta], efectivos)

        assert robustez.componentes_bootstrap.at[etiqueta] == cantidad

    assert icc_2016.indices.global_competitividad is indice
    assert icc_2016.hiperparametros.indices is registro
    assert icc_2016.hiperparametros.pca is None
    assert icc_2016.pca.modelo is None
    assert robustez.pesos_bootstrap.nunique(axis=1).gt(1).any()


def test_bootstrap_excluye_faltantes_solo_del_ajuste(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Remuestrear filas completas conservando todas las unidades al evaluar."""
    datos = datos_robustez.copy()
    datos.iloc[0, 0] = np.nan

    configuracion = icc_2016.indices.configuracion

    assert configuracion is not None

    icc_2016.indices.calcular(configuracion, matriz=datos)

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=3, semilla=7, tipo_tratamiento="excluir_incompletos"
    )

    robustez = icc_2016.robustez

    assert robustez.unidades_ajuste == tuple(datos.index[1:])
    assert robustez.posiciones_remuestreo.shape == (len(datos) - 1, 3)

    pd.testing.assert_index_equal(robustez.indices_bootstrap.index, datos.index)

    assert robustez.indices_bootstrap.iloc[0].isna().all()
    assert resumen.iloc[0]["Muestras válidas"] == 0
    assert pd.isna(resumen.iloc[0]["Media"])
    assert robustez.indices_bootstrap.iloc[1:].notna().all().all()


def test_estimador_personalizado_no_modifica_matrices_ni_remuestras_posteriores(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Aislar las escrituras del estimador tanto al ajustar como al evaluar."""
    medias: list[float] = []

    def estimar(muestra: pd.DataFrame, original: pd.DataFrame) -> pd.Series:
        """Alterar las entradas del estimador para comprobar el aislamiento de las matrices."""
        medias.append(float(muestra.iloc[:, 0].mean()))
        resultado = original.iloc[:, 0].copy()

        muestra.iloc[:, :] = -999.0
        original.iloc[:, :] = -999.0

        return resultado

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=3, estimador=estimar, semilla=17
    )

    np.testing.assert_allclose(resumen["Media"], datos_robustez.iloc[:, 0])

    for indice, posiciones in enumerate(
        icc_2016.robustez.posiciones_remuestreo.T.to_numpy()
    ):
        assert medias[indice] == pytest.approx(
            datos_robustez.iloc[posiciones, 0].mean()
        )

    matriz = icc_2016.ejecucion.matriz_indices

    assert matriz is not None

    pd.testing.assert_frame_equal(matriz, datos_robustez)


def test_remuestras_sin_indices_observados_conservan_las_ausencias(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Conservar los índices ausentes sin atribuirles incertidumbre ni observaciones."""

    def estimar(_muestra: pd.DataFrame, original: pd.DataFrame) -> pd.Series:
        """Devolver índices ausentes para todas las unidades originales."""
        return pd.Series(np.nan, index=original.index)

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=3, estimador=estimar, muestras_invalidas="omitir"
    )

    assert resumen["Muestras válidas"].eq(0).all()
    assert resumen["Media"].isna().all()
    assert resumen["Inferior"].isna().all()
    assert resumen["Superior"].isna().all()
    assert icc_2016.robustez.fallos_bootstrap.empty


@pytest.mark.parametrize("politica", ["error", "omitir"])
def test_bootstrap_fallido_conserva_resultados_y_parametros_anteriores(
    icc_2016: ICC, datos_robustez: pd.DataFrame, politica: str
) -> None:
    """No mezclar resultados parciales de un intento fallido con el último bootstrap válido."""
    robustez = icc_2016.robustez

    robustez.bootstrapping(n_muestras=3, metodo_pesos="fijos", semilla=19)

    anterior = robustez.indices_bootstrap
    resumen = robustez.resumen_bootstrap
    posiciones = robustez.posiciones_remuestreo
    parametros = icc_2016.hiperparametros.bootstrap

    def fallar(muestra: pd.DataFrame, original: pd.DataFrame) -> pd.Series:
        """Simular un ajuste degenerado para verificar que se conserva el análisis anterior."""
        raise ValueError("Ajuste degenerado de prueba")

    with pytest.raises(ValueError):
        robustez.bootstrapping(
            n_muestras=3,
            muestras_invalidas=cast(Literal["error", "omitir"], politica),
            estimador=fallar,
        )

    assert robustez.indices_bootstrap is anterior
    assert robustez.resumen_bootstrap is resumen
    assert robustez.posiciones_remuestreo is posiciones
    assert icc_2016.hiperparametros.bootstrap is parametros


def test_bootstrap_omite_remuestras_invalidas_y_registra_sus_motivos(
    icc_2016: ICC, datos_robustez: pd.DataFrame
) -> None:
    """Conservar las etiquetas de intentos y resumir solo las evaluaciones estimables."""
    llamadas = 0

    def estimar(muestra: pd.DataFrame, original: pd.DataFrame) -> pd.Series:
        """Rechazar dos remuestras y evaluar las demás mediante la media muestral."""
        nonlocal llamadas
        llamadas += 1
        if llamadas in (2, 4):
            raise ValueError("Remuestra inválida de prueba")

        return pd.Series(float(muestra.iloc[:, 0].mean()), index=original.index)

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=5, estimador=estimar, muestras_invalidas="omitir", semilla=5
    )

    robustez = icc_2016.robustez

    assert list(robustez.indices_bootstrap.columns) == [1, 3, 5]
    assert robustez.fallos_bootstrap["Iteración"].to_list() == [2, 4]
    assert robustez.fallos_bootstrap["Motivo"].str.contains("inválida de prueba").all()
    assert robustez.parametros_bootstrap["validas"] == 3
    assert resumen["Muestras válidas"].eq(3).all()

    for etiqueta in (1, 3, 5):
        posiciones = robustez.posiciones_remuestreo[etiqueta].to_numpy(dtype=int)
        esperado = datos_robustez.iloc[:, 0].iloc[posiciones].mean()

        np.testing.assert_allclose(robustez.indices_bootstrap[etiqueta], esperado)


def test_resumen_bootstrap_respeta_cuantiles_empiricos_y_observaciones_validas() -> (
    None
):
    """Contrastar los cuantiles ceil(B*p), la desviación muestral y los NaN."""
    muestras = pd.DataFrame(
        [
            [0, 10, 20, 30],
            [5, np.nan, 15, np.nan],
            [np.nan, 7, np.nan, np.nan],
            [np.nan] * 4,
        ],
        index=["A", "B", "C", "D"],
    )

    resultado = AnalisisRobustez._resumir(muestras, 0.5)

    np.testing.assert_allclose(resultado["Media"], [15, 10, 7, np.nan], equal_nan=True)
    np.testing.assert_allclose(
        resultado["Desviación estándar"],
        [np.sqrt(500 / 3), np.sqrt(50), np.nan, np.nan],
        equal_nan=True,
    )

    np.testing.assert_allclose(
        resultado["Inferior"], [0, 5, np.nan, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(
        resultado["Superior"], [20, 15, np.nan, np.nan], equal_nan=True
    )

    assert resultado["Muestras válidas"].to_list() == [4, 2, 1, 0]


def test_rankings_bootstrap_conservan_empates_y_ausencias(icc_2016: ICC) -> None:
    """Asignar posiciones medias a empates sin incluir unidades sin índice."""
    robustez = icc_2016.robustez
    robustez.indices_bootstrap = pd.DataFrame(
        [[90, 50], [90, 10], [10, np.nan]], index=["A", "B", "C"], columns=[1, 2]
    )

    resultado = robustez.rankings_bootstrap

    np.testing.assert_allclose(resultado[1], [1.5, 1.5, 3])
    np.testing.assert_allclose(resultado[2], [1, 2, np.nan], equal_nan=True)

    resultado.iloc[0, 0] = 100

    assert robustez.rankings_bootstrap.iloc[0, 0] == 1.5


@pytest.mark.parametrize(
    "parametro,valor",
    [
        ("n_muestras", 1),
        ("n_muestras", True),
        ("nivel_confianza", 0.0),
        ("nivel_confianza", 1.0),
        ("nivel_confianza", np.nan),
        ("varianza_minima", 2.0),
        ("metodo_pesos", "otro"),
        ("muestras_invalidas", "otra"),
        ("tipo_tratamiento", "otro"),
        ("semilla", -1),
        ("semilla", True),
    ],
)
def test_opciones_invalidas_no_borran_un_bootstrap_valido(
    icc_2016: ICC, datos_robustez: pd.DataFrame, parametro: str, valor: object
) -> None:
    """Rechazar parámetros inválidos sin reemplazar resultados ni decisiones previas."""
    robustez = icc_2016.robustez

    robustez.bootstrapping(n_muestras=2, metodo_pesos="fijos")

    resumen = robustez.resumen_bootstrap
    registro = icc_2016.hiperparametros.bootstrap

    assert registro is not None

    opciones = cast(ParametrosBootstrap, {**registro, parametro: valor})

    with pytest.raises(ValueError):
        robustez.bootstrapping(**opciones)

    assert robustez.resumen_bootstrap is resumen
    assert icc_2016.hiperparametros.bootstrap is registro


@pytest.mark.parametrize("metodo", ["fijos", "pca"])
def test_bootstrap_alternativo_aisla_pca_y_permite_repetir(
    icc_2016: ICC, datos_robustez: pd.DataFrame, metodo: Literal["fijos", "pca"]
) -> None:
    """Repetir decisiones alternativas sin modificar PCA, pesos ni resultados originales."""
    icc_2016.pca.construir_pca(matriz=datos_robustez, varianza_minima=0.9)
    configuracion = icc_2016.hiperparametros.indices
    assert configuracion is not None
    icc_2016.indices.calcular(configuracion, matriz=datos_robustez, metodo_pesos=metodo)
    modelo = icc_2016.pca.modelo
    indice = icc_2016.indices.global_competitividad
    pesos = icc_2016.indices.pesos_variables.copy()
    alternativa = icc_2016.hiperparametros.copiar()
    alternativa.indices = replace(configuracion, alpha=0.3)
    assert alternativa.pca is not None
    alternativa.pca["varianza_minima"] = 0.5

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=3,
        semilla=31,
        hiperparametros=alternativa,
        metodo_pesos=metodo,
        varianza_minima=0.6 if metodo == "fijos" else 0.5,
    )
    assert resumen["Muestras válidas"].eq(3).all()
    if metodo == "fijos":
        esperado = 0.3 * datos_robustez.iloc[:, :2].mean(axis=1)
        esperado += 0.7 * datos_robustez.iloc[:, 2:].mean(axis=1)
        np.testing.assert_allclose(resumen["Media"], esperado)

    registro = icc_2016.hiperparametros
    escenario = icc_2016.ejecucion.escenario_bootstrap
    assert registro.bootstrap is not None and escenario is not None
    assert registro.bootstrap["n_muestras"] == 3
    assert registro.bootstrap["varianza_minima"] == (0.6 if metodo == "fijos" else 0.5)
    assert registro.pca is not None and registro.pca["varianza_minima"] == 0.9
    assert escenario is not alternativa
    assert escenario.pca == alternativa.pca
    assert icc_2016.pca.modelo is modelo
    assert icc_2016.indices.global_competitividad is indice
    assert icc_2016.hiperparametros.indices == configuracion
    pd.testing.assert_series_equal(icc_2016.indices.pesos_variables, pesos)
    repetido = icc_2016.robustez.bootstrapping(
        **registro.bootstrap, hiperparametros=escenario
    )
    pd.testing.assert_frame_equal(resumen, repetido)
    media = icc_2016.robustez.resumen_bootstrap.iloc[0, 0]
    resumen.iloc[0, 0] = -999.0
    assert icc_2016.robustez.resumen_bootstrap.iloc[0, 0] == media
    PCA(icc_2016).construir_pca(matriz=datos_robustez, varianza_minima=0.4)
    assert registro.pca["varianza_minima"] == 0.9
