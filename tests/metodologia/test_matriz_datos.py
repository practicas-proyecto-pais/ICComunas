"""Pivotado, metadatos y normalización a partir de las fuentes de 2016."""

import numpy as np
import pandas as pd
import pytest

from src import ICC
from src._constantes import NIVELES_VARIABLE, UNIDAD_TERRITORIAL
from src._tipos import TipoDatoInvalido, Variable
from tests.conftest import (
    N_COMUNAS_2016,
    N_ENCUESTA_NORMALIZADAS_2016,
    N_EXTERNAS_2016,
    N_INDICADORES_2016,
    N_NORMALIZADAS_2016,
    N_PREGUNTAS_2016,
)

GINI: tuple[str, str, str, str, str] = (
    "Sociedad",
    "Externa",
    "GINI",
    "negativo",
    "Movilidad Social",
)
PREGUNTA_ABIERTA: Variable = Variable(
    "Gobernanza", "Encuesta", "15", None, "Proyecto de Desarrollo"
)


@pytest.mark.parametrize(
    ("externos", "encuesta", "columnas"),
    [
        (True, False, N_EXTERNAS_2016),
        (False, True, N_PREGUNTAS_2016),
        (True, True, N_INDICADORES_2016),
    ],
)
def test_construccion_con_fuentes_independientes(
    icc_2016: ICC, externos: bool, encuesta: bool, columnas: int
) -> None:
    """Construir cada fuente o su unión sin incorporar territorios del registro."""
    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=externos, incluir_encuesta=encuesta, invalidos="error"
    )

    assert matriz.shape == (N_COMUNAS_2016, columnas)
    assert matriz.index.name == UNIDAD_TERRITORIAL
    assert matriz.columns.names == NIVELES_VARIABLE
    assert matriz.columns.nlevels == 5

    assert icc_2016.matriz.atributos.index.to_list() == matriz.columns.to_list()
    assert icc_2016.matriz.atributos.index.names == NIVELES_VARIABLE
    assert "Subsistema" not in icc_2016.matriz.atributos
    assert "sentido" not in icc_2016.matriz.atributos


def test_construccion_exige_alguna_fuente(icc_2016: ICC) -> None:
    """Rechazar una solicitud sin datos externos ni encuesta."""
    with pytest.raises(ValueError, match="al menos una fuente"):
        icc_2016.matriz.construir_matriz_datos(
            incluir_externos=False, incluir_encuesta=False, invalidos="error"
        )


def test_sentidos_identifican_columnas_sin_perder_observaciones(
    icc_2016: ICC, matriz_2016: pd.DataFrame
) -> None:
    """Alinear el sentido de ambas fuentes sin alterar sus valores ni sus NaN."""
    columnas = matriz_2016.columns

    assert GINI in columnas
    assert ("Economía", "Encuesta", "1", "positivo", "Dinámica Empresarial") in columnas
    assert pd.isna(columnas[columnas.get_level_values("Variable") == "15"][0][3])

    for matriz in (
        icc_2016.matriz.tratar_fuente_externa(invalidos="error"),
        icc_2016.matriz.tratar_fuente_encuesta(invalidos="error"),
    ):
        assert matriz.columns.names == NIVELES_VARIABLE

        pd.testing.assert_frame_equal(
            matriz_2016.loc[:, matriz.columns], matriz, check_column_type=False
        )


def test_sentidos_se_canonicalizan_en_el_identificador(icc_2016: ICC) -> None:
    """Usar las mismas orientaciones canónicas para identificar y normalizar."""
    filas = icc_2016.datos_externos["Variable"].eq("GINI")
    icc_2016.datos_externos.loc[filas, "Sentido"] = " NEGATIVO "
    icc_2016.preguntas_indices["1"]["Sentido"] = " POSITIVO "

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    assert GINI in matriz.columns
    assert (
        "Economía",
        "Encuesta",
        "1",
        "positivo",
        "Dinámica Empresarial",
    ) in matriz.columns

    normalizada = icc_2016.matriz.normalizar_matriz()

    assert normalizada.columns.names == NIVELES_VARIABLE
    assert set(normalizada.columns.get_level_values("Sentido")) == {
        "positivo",
        "negativo",
    }


def test_encuesta_se_pivota_sin_reponderar(
    icc_2016: ICC, matriz_2016: pd.DataFrame
) -> None:
    """Conservar los promedios originales y los NaN de la pregunta abierta."""

    assert matriz_2016.loc[
        "Arica", ("Economía", "Encuesta", "1", "positivo", "Dinámica Empresarial")
    ] == pytest.approx(2.96638655462185)
    assert matriz_2016[PREGUNTA_ABIERTA.como_tupla()].isna().all()
    assert icc_2016.matriz.cobertura.at[PREGUNTA_ABIERTA.como_tupla()] == 0.0
    assert icc_2016.matriz.cobertura[GINI] == 1.0
    assert matriz_2016.loc["Arica", GINI] == pytest.approx(0.4362)


@pytest.mark.parametrize("fuente", ["Externa", "Encuesta"])
def test_duplicados_por_unidad_y_variable_se_rechazan(
    icc_2016: ICC, fuente: str
) -> None:
    """Evitar agregaciones implícitas de observaciones repetidas."""
    if fuente == "Externa":
        datos = icc_2016.datos_externos
        icc_2016.datos_externos = pd.concat([datos, datos.iloc[[0]]], ignore_index=True)
    else:
        datos = icc_2016.datos_encuesta
        icc_2016.datos_encuesta = pd.concat([datos, datos.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="repetid"):
        icc_2016.matriz.construir_matriz_datos(
            incluir_externos=True, incluir_encuesta=True, invalidos="error"
        )


@pytest.mark.parametrize("valor", [None, "  "])
def test_identificadores_vacios_se_rechazan(icc_2016: ICC, valor: str | None) -> None:
    """No crear filas territoriales a partir de claves ausentes."""
    icc_2016.datos_externos.loc[0, UNIDAD_TERRITORIAL] = valor

    with pytest.raises(ValueError, match="identificadores vacíos"):
        icc_2016.matriz.tratar_fuente_externa(invalidos="error")


def test_identificadores_se_limpian_antes_de_pivotar(icc_2016: ICC) -> None:
    """Los espacios en claves no deben crear variables o unidades adicionales."""
    icc_2016.datos_externos.loc[0, UNIDAD_TERRITORIAL] = " Arica "
    icc_2016.datos_externos.loc[0, "Variable"] = " TASA PARTICIPACION "

    matriz = icc_2016.matriz.tratar_fuente_externa(invalidos="error")

    assert matriz.shape == (N_COMUNAS_2016, N_EXTERNAS_2016)
    assert matriz.loc[
        "Arica",
        ("Economía", "Externa", "TASA PARTICIPACION", "positivo", "Mercado de Trabajo"),
    ] == (pytest.approx(0.7581559735))


@pytest.mark.parametrize("error_metadatos", ["ausentes", "subsistema"])
def test_preguntas_exigen_metadatos_territorialmente_neutros(
    icc_2016: ICC, error_metadatos: str
) -> None:
    """Exigir un subsistema explícito sin inferirlo de otras preguntas."""
    if error_metadatos == "ausentes":
        icc_2016.preguntas_indices.pop("1")
    else:
        icc_2016.preguntas_indices["1"]["Subsistema"] = " "

    with pytest.raises(ValueError, match="metadatos|subsistema"):
        icc_2016.matriz.tratar_fuente_encuesta(invalidos="error")


@pytest.mark.parametrize("valor", ["0", "8", "inf", "sin dato"])
def test_encuesta_rechaza_o_conserva_invalidos_como_nan(
    icc_2016: ICC, valor: str
) -> None:
    """Aplicar la política numérica y la escala [1, 7] sin imputar valores."""
    icc_2016.datos_encuesta.loc[0, "Valor"] = valor

    with pytest.raises(ValueError):
        icc_2016.matriz.tratar_fuente_encuesta(invalidos="error")

    matriz = icc_2016.matriz.tratar_fuente_encuesta(invalidos="faltante")

    pregunta = ("Economía", "Encuesta", "1", "positivo", "Dinámica Empresarial")
    assert matriz[pregunta].isna().at["Arica"]


def test_gini_se_invierte_desde_la_fuente(
    icc_2016: ICC, matriz_2016: pd.DataFrame, normalizada_2016: pd.DataFrame
) -> None:
    """Un GINI menor debe dar un puntaje mayor sin proporcionar un mapeo."""
    gini = matriz_2016[GINI]
    esperado = 100.0 * (gini.max() - gini) / (gini.max() - gini.min())

    np.testing.assert_allclose(normalizada_2016[GINI], esperado, atol=1e-12)

    assert normalizada_2016.at[gini.idxmin(), GINI] == pytest.approx(100.0)
    assert normalizada_2016.at[gini.idxmax(), GINI] == pytest.approx(0.0)
    assert icc_2016.matriz.parametros_normalizacion.loc[GINI, "sentido"] == "negativo"


def test_pregunta_44_positiva_y_15_sin_observaciones(
    icc_2016: ICC, matriz_2016: pd.DataFrame, normalizada_2016: pd.DataFrame
) -> None:
    """Interpretar el acuerdo con baja corrupción y excluir la pregunta abierta."""
    variable = Variable(
        "Gobernanza", "Encuesta", "44", "positivo", "Proyecto de Desarrollo"
    )
    esperado = 100.0 * (matriz_2016[variable.como_tupla()] - 1.0) / 6.0

    np.testing.assert_allclose(normalizada_2016[variable.como_tupla()], esperado)

    assert PREGUNTA_ABIERTA.como_tupla() not in normalizada_2016.columns

    parametros = icc_2016.matriz.parametros_normalizacion
    registro = parametros.loc[[PREGUNTA_ABIERTA.como_tupla()]].iloc[0]

    assert registro["exclusion"] == "sin_observaciones"
    assert pd.isna(registro["sentido"])


@pytest.mark.parametrize("fuente", ["Externa", "Encuesta"])
@pytest.mark.parametrize(
    "caso,invalidos",
    [
        ("ausente", "error"),
        ("invalido", "error"),
        ("ausente", "faltante"),
        ("nulo", "faltante"),
        ("vacio", "faltante"),
        ("invalido", "faltante"),
    ],
)
def test_sentido_ausente_o_invalido_no_se_supone_positivo(
    icc_2016: ICC, fuente: str, caso: str, invalidos: TipoDatoInvalido
) -> None:
    """Aplicar la política elegida sin inferir orientaciones ni perder datos crudos."""
    sentido = {"nulo": None, "vacio": "  ", "invalido": "desconocido"}.get(caso)
    if fuente == "Externa":
        if caso == "ausente":
            icc_2016.datos_externos = icc_2016.datos_externos.drop(columns="Sentido")
        else:
            icc_2016.datos_externos["Sentido"] = sentido
    else:
        if caso == "ausente":
            icc_2016.preguntas_indices["1"].pop("Sentido")
        else:
            icc_2016.preguntas_indices["1"]["Sentido"] = sentido

    if invalidos == "error":
        with pytest.raises(ValueError, match="Sentido"):
            icc_2016.matriz.construir_matriz_datos(
                incluir_externos=True, incluir_encuesta=True, invalidos=invalidos
            )

        return

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos=invalidos
    )

    sin_sentido = matriz.columns.get_level_values("Sentido").isna()
    afectadas = sin_sentido & (matriz.columns.get_level_values("Fuente") == fuente)
    if fuente == "Encuesta":
        afectadas &= matriz.columns.get_level_values("Variable") == "1"

    assert matriz.shape == (N_COMUNAS_2016, N_INDICADORES_2016)
    assert afectadas.sum() == (N_EXTERNAS_2016 if fuente == "Externa" else 1)
    assert matriz.loc[:, afectadas].notna().all().all()

    normalizada = icc_2016.matriz.normalizar_matriz()

    assert not np.asarray(normalizada.columns.get_level_values("Sentido").isna()).any()

    parametros = icc_2016.matriz.parametros_normalizacion

    assert (
        parametros.loc[matriz.columns[afectadas], "exclusion"].eq("sin_sentido").all()
    )

    original = icc_2016.matriz.matriz_completa

    assert original is not None

    pd.testing.assert_frame_equal(original, matriz)


@pytest.mark.parametrize(
    "atributo,valor",
    [
        ("Sentido", "negativo"),
        ("Categoría", "Otra categoría"),
        ("Descripción", "Otro indicador."),
    ],
)
def test_metadatos_de_variable_deben_coincidir_entre_territorios(
    icc_2016: ICC, atributo: str, valor: str
) -> None:
    """Rechazar definiciones contradictorias antes de crear columnas adicionales."""
    icc_2016.datos_externos.loc[0, atributo] = valor

    with pytest.raises(ValueError, match="metadatos.*inconsistentes"):
        icc_2016.matriz.tratar_fuente_externa(invalidos="error")


@pytest.mark.parametrize("fuente", ["Externa", "Encuesta"])
def test_fuente_sin_atributo_sentido_conserva_sus_columnas(
    icc_2016: ICC, fuente: str
) -> None:
    """Conservar una fuente completa sin orientación cuando se admiten faltantes."""
    if fuente == "Externa":
        icc_2016.datos_externos = icc_2016.datos_externos.drop(columns="Sentido")
    else:
        for atributos in icc_2016.preguntas_indices.values():
            atributos.pop("Sentido")

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=fuente == "Externa",
        incluir_encuesta=fuente == "Encuesta",
        invalidos="faltante",
    )

    assert matriz.shape == (
        N_COMUNAS_2016,
        N_EXTERNAS_2016 if fuente == "Externa" else N_PREGUNTAS_2016,
    )
    assert np.asarray(matriz.columns.get_level_values("Sentido").isna()).all()
    assert icc_2016.matriz.atributos.index.equals(matriz.columns)
    assert icc_2016.matriz.normalizar_matriz().shape == (N_COMUNAS_2016, 0)

    parametros = icc_2016.matriz.parametros_normalizacion
    observadas = matriz.notna().any()

    assert parametros.loc[observadas, "exclusion"].eq("sin_sentido").all()
    assert parametros.loc[~observadas, "exclusion"].eq("sin_observaciones").all()


def test_sentido_json_negativo_se_aplica_automaticamente(icc_2016: ICC) -> None:
    """Usar el JSON como fuente de orientación para preguntas futuras."""
    icc_2016.preguntas_indices["1"]["Sentido"] = "negativo"

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=False, incluir_encuesta=True, invalidos="error"
    )

    variable: Variable = Variable(
        "Economía",
        "Encuesta",
        "1",
        "negativo",
        "Dinámica Empresarial",
    )

    normalizada = icc_2016.matriz.normalizar_matriz(limites={variable: (1.0, 7.0)})

    np.testing.assert_allclose(
        normalizada[variable.como_tupla()],
        100.0 * (7.0 - matriz[variable.como_tupla()]) / 6.0,
    )


def test_pregunta_abierta_numerica_exige_sentido(icc_2016: ICC) -> None:
    """No aceptar datos numéricos nuevos con un sentido declarado nulo."""
    abiertas = icc_2016.datos_encuesta["Pregunta"].eq("15")
    icc_2016.datos_encuesta.loc[abiertas, "Valor"] = "4"

    with pytest.raises(ValueError, match="Sentido"):
        icc_2016.matriz.construir_matriz_datos(
            incluir_externos=False, incluir_encuesta=True, invalidos="error"
        )


@pytest.mark.parametrize(
    ("valor", "exclusion"), [("0.4", "sin_variacion"), (None, "sin_observaciones")]
)
def test_variables_no_normalizables_quedan_registradas(
    icc_2016: ICC, valor: str | None, exclusion: str
) -> None:
    """Conservar la trazabilidad de variables excluidas sin imputarlas."""
    filas = icc_2016.datos_externos["Variable"].eq("GINI")
    icc_2016.datos_externos.loc[filas, "Valor"] = valor

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos="error"
    )

    normalizada = icc_2016.matriz.normalizar_matriz()

    assert GINI not in normalizada.columns
    assert GINI in icc_2016.matriz.atributos.index
    assert icc_2016.matriz.parametros_normalizacion.loc[GINI, "exclusion"] == exclusion


def test_constantes_pueden_rechazarse_expresamente(icc_2016: ICC) -> None:
    """Detener la normalización si se solicita la política estricta."""
    icc_2016.datos_externos.loc[:, "Valor"] = "1"

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos="error"
    )

    with pytest.raises(ValueError, match="sin variación"):
        icc_2016.matriz.normalizar_matriz(constantes="error")


@pytest.mark.parametrize(
    "limites", [(1.0, 1.0), (1.0, 0.0), (np.nan, 1.0), (0.0, np.inf), (0.0, 0.1)]
)
def test_limites_invalidos_o_incompatibles_se_rechazan(
    icc_2016: ICC, matriz_2016: pd.DataFrame, limites: tuple[float, float]
) -> None:
    """No recortar silenciosamente valores fuera de los límites de referencia."""
    with pytest.raises(ValueError, match="[Ll]ímites"):
        icc_2016.matriz.normalizar_matriz(limites={Variable.desde_tupla(GINI): limites})


def test_limites_teoricos_respetan_el_sentido_negativo(
    icc_2016: ICC, matriz_2016: pd.DataFrame
) -> None:
    """Aplicar el intervalo de referencia completo sin recalibrarlo a la muestra."""
    normalizada = icc_2016.matriz.normalizar_matriz(
        limites={Variable.desde_tupla(GINI): (0.0, 1.0)}
    )

    np.testing.assert_allclose(normalizada[GINI], 100.0 * (1.0 - matriz_2016[GINI]))


def test_limites_de_variables_desconocidas_se_rechazan(
    icc_2016: ICC, matriz_2016: pd.DataFrame
) -> None:
    """Detectar claves erróneas en límites de referencia proporcionados."""
    variable: Variable = Variable("Sociedad", "Externa", "No existe", "positivo", None)

    with pytest.raises(ValueError, match="Variables desconocidas"):
        icc_2016.matriz.normalizar_matriz(limites={variable: (0.0, 1.0)})


def test_error_de_normalizacion_no_sobrescribe_resultados_validos(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Conservar los últimos resultados válidos si se rechazan nuevos límites."""
    parametros = icc_2016.matriz.parametros_normalizacion.copy(deep=True)

    with pytest.raises(ValueError):
        icc_2016.matriz.normalizar_matriz(
            limites={Variable.desde_tupla(GINI): (1.0, 0.0)}
        )

    pd.testing.assert_frame_equal(icc_2016.matriz.parametros_normalizacion, parametros)

    resultado = icc_2016.matriz.matriz_completa_normalizada

    assert resultado is not None

    pd.testing.assert_frame_equal(resultado, normalizada_2016)


@pytest.mark.parametrize("metodo", ["normalizar_matriz", "obtener_subsistema"])
def test_etapas_exigen_matriz_previa(icc_2016: ICC, metodo: str) -> None:
    """Dar un diagnóstico explícito antes de ejecutar etapas fuera de orden."""
    with pytest.raises(RuntimeError, match="[Pp]rimero|disponible"):
        if metodo == "normalizar_matriz":
            icc_2016.matriz.normalizar_matriz()
        else:
            icc_2016.matriz.obtener_subsistema("Sociedad")


def test_resultados_devuelven_copias(
    icc_2016: ICC, matriz_2016: pd.DataFrame, normalizada_2016: pd.DataFrame
) -> None:
    """Las modificaciones del consumidor no deben cambiar las matrices guardadas."""
    matriz_2016.loc["Arica", GINI] = -1.0
    normalizada_2016.loc["Arica", GINI] = -1.0

    submatriz = icc_2016.matriz.obtener_subsistema("Sociedad")
    submatriz.loc["Arica", GINI] = -2.0

    assert icc_2016.matriz.matriz_completa is not None
    assert icc_2016.matriz.matriz_completa_normalizada is not None
    assert icc_2016.matriz.matriz_completa.loc["Arica", GINI] == pytest.approx(0.4362)
    assert icc_2016.matriz.matriz_completa_normalizada[GINI].ge(0.0).all()


@pytest.mark.parametrize(
    ("externa", "interna"),
    [
        ("Categoría", "Categoría"),
        ("Categoria", "categoría"),
        ("categoria", "Categoria"),
    ],
)
def test_categorias_de_ambas_fuentes_se_unifican(
    icc_2016: ICC, externa: str, interna: str
) -> None:
    """Resolver categorías proporcionadas explícitamente sin separar sus alias."""
    icc_2016.datos_externos = icc_2016.datos_externos.rename(
        columns={"Categoría": externa}
    )
    icc_2016.datos_externos[externa] = "Categoría de prueba"

    for atributos in icc_2016.preguntas_indices.values():
        atributos.pop("Categoría")
        atributos[interna] = "Categoría de prueba"

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    icc_2016.matriz.normalizar_matriz()

    categorias = icc_2016.indices.indice_categoria()

    assert categorias.shape == (N_COMUNAS_2016, 5)
    assert categorias.notna().all().all()


@pytest.mark.parametrize("fuente", ["Externa", "Encuesta"])
@pytest.mark.parametrize(
    "alias,valor", [("sentido", "negativo"), ("descripcion", "Otro indicador.")]
)
def test_alias_de_atributos_duplicados_se_rechazan(
    icc_2016: ICC, fuente: str, alias: str, valor: str
) -> None:
    """No elegir arbitrariamente entre dos campos del mismo atributo."""
    if fuente == "Externa":
        icc_2016.datos_externos[alias] = valor
    else:
        icc_2016.preguntas_indices["1"][alias] = valor

    with pytest.raises(ValueError, match="atributos duplicados"):
        icc_2016.matriz.construir_matriz_datos(
            incluir_externos=True, incluir_encuesta=True, invalidos="error"
        )


def test_categorias_de_2016_identifican_variables_sin_duplicar_observaciones(
    icc_2016: ICC, matriz_2016: pd.DataFrame
) -> None:
    """Conservar las asignaciones actuales sin duplicar observaciones."""

    assert "Categoría" not in icc_2016.matriz.atributos.columns

    ingresos: Variable = Variable(
        "Economía",
        "Externa",
        "INGRESOS",
        "positivo",
        "Productividad",
    )

    assert ingresos.como_tupla() in matriz_2016.columns
    assert GINI in matriz_2016.columns
    assert (
        "Sociedad",
        "Encuesta",
        "28",
        "positivo",
        "Confianza",
    ) in matriz_2016.columns

    pendientes = matriz_2016.columns[
        matriz_2016.columns.get_level_values("Categoría").isna()
    ]

    assert pendientes.empty
    assert isinstance(matriz_2016.columns, pd.MultiIndex)
    assert matriz_2016.columns.droplevel(["Sentido", "Categoría"]).is_unique

    for variable in map(Variable.desde_tupla, matriz_2016.columns):
        datos = (
            icc_2016.datos_externos
            if variable.fuente == "Externa"
            else icc_2016.datos_encuesta
        )
        identificador = "Variable" if variable.fuente == "Externa" else "Pregunta"
        origen = datos.loc[datos[identificador].eq(variable.nombre)].set_index(
            UNIDAD_TERRITORIAL
        )

        esperados = pd.to_numeric(origen["Valor"], errors="coerce").reindex(
            matriz_2016.index
        )

        np.testing.assert_allclose(
            matriz_2016[variable.como_tupla()], esperados, equal_nan=True
        )


@pytest.mark.parametrize("fuente", ["Externa", "Encuesta"])
def test_categoria_ausente_no_impide_normalizar_ni_borra_observaciones(
    icc_2016: ICC, fuente: str
) -> None:
    """Mantener los datos numéricos disponibles antes de la asignación conceptual."""
    if fuente == "Externa":
        icc_2016.datos_externos = icc_2016.datos_externos.drop(columns="Categoría")
    else:
        for atributos in icc_2016.preguntas_indices.values():
            atributos.pop("Categoría")

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=fuente == "Externa",
        incluir_encuesta=fuente == "Encuesta",
        invalidos="error",
    )

    assert np.asarray(matriz.columns.get_level_values("Categoría").isna()).all()

    normalizada = icc_2016.matriz.normalizar_matriz()

    assert normalizada.shape == (
        N_COMUNAS_2016,
        N_EXTERNAS_2016 if fuente == "Externa" else N_ENCUESTA_NORMALIZADAS_2016,
    )
    assert normalizada.columns.names == NIVELES_VARIABLE
    assert np.asarray(normalizada.columns.get_level_values("Categoría").isna()).all()


@pytest.mark.parametrize("valor", [None, "", "   "])
def test_categoria_vacia_se_conserva_como_nan(icc_2016: ICC, valor: str | None) -> None:
    """Representar asignaciones vacías sin crear etiquetas conceptuales ficticias."""
    icc_2016.datos_externos["Categoría"] = valor

    matriz = icc_2016.matriz.tratar_fuente_externa(invalidos="error")

    assert np.asarray(matriz.columns.get_level_values("Categoría").isna()).all()
    assert matriz.notna().all().all()


def test_descripciones_unifican_las_referencias_sin_ampliar_los_identificadores(
    icc_2016: ICC, matriz_2016: pd.DataFrame, normalizada_2016: pd.DataFrame
) -> None:
    """Consultar textos de ambas fuentes manteniendo las matrices numéricas."""
    atributos = icc_2016.matriz.atributos

    assert atributos.columns.to_list() == ["Descripción"]
    assert atributos["Descripción"].notna().all()
    assert (
        atributos["Descripción"]
        .map(lambda valor: isinstance(valor, str) and bool(valor.strip()))
        .all()
    )
    assert atributos["Descripción"][GINI] == "COEFICIENTE DE GINI"
    assert icc_2016.preguntas_indices["1"]["Descripción"] == (
        "En la ciudad operan empresas con tecnología de punta, a nivel internacional."
    )

    assert all("Pregunta" not in datos for datos in icc_2016.preguntas_indices.values())
    assert matriz_2016.columns.names == NIVELES_VARIABLE
    assert matriz_2016.shape == (
        N_COMUNAS_2016,
        N_INDICADORES_2016,
    ) and normalizada_2016.shape == (N_COMUNAS_2016, N_NORMALIZADAS_2016)
    assert "Descripción" not in NIVELES_VARIABLE
    assert np.issubdtype(matriz_2016.to_numpy().dtype, np.floating)


def test_ausencia_de_descripcion_no_cambia_los_valores_ni_su_normalizacion(
    icc_2016: ICC,
    matriz_2016: pd.DataFrame,
    normalizada_2016: pd.DataFrame,
    limites_encuesta: dict[Variable, tuple[float, float]],
) -> None:
    """Permitir metadatos incompletos sin alterar la cobertura ni los puntajes."""
    icc_2016.datos_externos = icc_2016.datos_externos.drop(columns="Descripción")

    for atributos in icc_2016.preguntas_indices.values():
        atributos.pop("Descripción")

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    normalizada = icc_2016.matriz.normalizar_matriz(limites=limites_encuesta)

    pd.testing.assert_frame_equal(matriz, matriz_2016)
    pd.testing.assert_frame_equal(normalizada, normalizada_2016)

    assert icc_2016.matriz.atributos["Descripción"].isna().all()


@pytest.mark.parametrize("nombre", ["Descripción", "descripcion", "DESCRIPCION"])
def test_descripciones_de_ambas_fuentes_se_unifican(icc_2016: ICC, nombre: str) -> None:
    """Evitar columnas diferentes por mayúsculas o tildes del mismo atributo."""
    icc_2016.datos_externos = icc_2016.datos_externos.rename(
        columns={"Descripción": nombre}
    )

    for atributos in icc_2016.preguntas_indices.values():
        atributos[nombre] = atributos.pop("Descripción")

    icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    assert icc_2016.matriz.atributos.columns.to_list() == ["Descripción"]
    assert icc_2016.matriz.atributos["Descripción"].notna().all()


def test_construccion_fallida_conserva_el_analisis_completo(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """No invalidar resultados si falla la segunda fuente de una reconstrucción."""
    icc_2016.reduccion.seleccion_variables()

    icc_2016.pca.construir_pca()

    indice = icc_2016.indices.calcular(metodo_pesos="pca")

    matriz = icc_2016.matriz
    completa = matriz.matriz_completa
    atributos = matriz.atributos
    parametros = matriz.parametros_normalizacion

    componentes = icc_2016.pca.componentes
    seleccionada = icc_2016.reduccion.matriz_seleccionada
    registro = icc_2016.hiperparametros.copiar()

    icc_2016.datos_encuesta.loc[0, "Valor"] = "INVALIDO"

    with pytest.raises(ValueError):
        matriz.construir_matriz_datos(
            incluir_externos=True, incluir_encuesta=True, invalidos="error"
        )

    assert icc_2016.matriz is matriz and matriz.matriz_completa is completa
    assert (
        matriz.atributos is atributos and matriz.parametros_normalizacion is parametros
    )
    assert icc_2016.pca.componentes is componentes
    assert icc_2016.reduccion.matriz_seleccionada is seleccionada
    assert matriz.matriz_completa_normalizada is not None

    pd.testing.assert_frame_equal(matriz.matriz_completa_normalizada, normalizada_2016)

    assert icc_2016.indices.global_competitividad is not None

    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, indice)

    assert icc_2016.hiperparametros == registro


@pytest.mark.parametrize("fuente_vacia", ["Externa", "Encuesta"])
def test_fuente_vacia_no_impide_construir_la_otra(
    icc_2016: ICC, matriz_2016: pd.DataFrame, fuente_vacia: str
) -> None:
    """No crear indicadores ni territorios a partir de metadatos sin observaciones."""
    if fuente_vacia == "Externa":
        icc_2016.datos_externos = icc_2016.datos_externos.iloc[:0].copy()
    else:
        icc_2016.datos_encuesta = icc_2016.datos_encuesta.iloc[:0].copy()

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    esperada = matriz_2016.loc[
        :, matriz_2016.columns.get_level_values("Fuente") != fuente_vacia
    ]

    pd.testing.assert_frame_equal(matriz, esperada, check_column_type=False)

    assert icc_2016.matriz.atributos.index.equals(matriz.columns)
    assert matriz.columns.names == NIVELES_VARIABLE


def test_fuentes_vacias_se_rechazan_sin_reemplazar_la_matriz(
    icc_2016: ICC, matriz_2016: pd.DataFrame
) -> None:
    """Informar la ausencia total de observaciones conservando el estado anterior."""
    icc_2016.datos_externos = icc_2016.datos_externos.iloc[:0].copy()
    icc_2016.datos_encuesta = icc_2016.datos_encuesta.iloc[:0].copy()

    with pytest.raises(ValueError, match="no contienen observaciones"):
        icc_2016.matriz.construir_matriz_datos(
            incluir_externos=True, incluir_encuesta=True, invalidos="error"
        )

    assert icc_2016.matriz.matriz_completa is not None

    pd.testing.assert_frame_equal(icc_2016.matriz.matriz_completa, matriz_2016)


def test_fuente_institucional_se_conserva_como_referencia(
    icc_2016: ICC, matriz_2016: pd.DataFrame
) -> None:
    """Distinguir la procedencia de los indicadores de su tipo de fuente."""
    icc_2016.datos_externos["Fuente"] = "Institución de origen"
    original = icc_2016.datos_externos.copy()

    matriz = icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    atributos = icc_2016.matriz.atributos
    externas = atributos.index.get_level_values("Fuente") == "Externa"

    pd.testing.assert_frame_equal(matriz, matriz_2016)
    pd.testing.assert_frame_equal(icc_2016.datos_externos, original)

    assert atributos.loc[externas, "fuente_original"].eq("Institución de origen").all()
    assert atributos.loc[~externas, "fuente_original"].isna().all()


def test_fuente_original_duplicada_no_se_sobrescribe(icc_2016: ICC) -> None:
    """Rechazar atributos ambiguos en lugar de perder una procedencia declarada."""
    icc_2016.datos_externos["Fuente"] = "Institución"
    icc_2016.datos_externos["fuente_original"] = "Otra institución"

    with pytest.raises(ValueError, match="mismo atributo"):
        icc_2016.matriz.tratar_fuente_externa(invalidos="error")
