"""Derivar indicadores del SII con comunas y años compatibles."""

from __future__ import annotations

from collections import defaultdict

from ._derivados import calcular_cociente, fila_derivada, valor_insumo
from .clasificacion import Clasificaciones, anotaciones_csv

RENTA = "sii/empresas:sii_renta_neta_informada_en_uf"
TRABAJADORES = "sii/empresas:sii_trabajadores_ponderados_por_meses_trabajados"
INSCRIPCIONES = "sii/inscripciones:sii_primeras_inscripciones_categoria_1"
EMPRESAS = "sii/empresas:sii_numero_de_empresas"
ALOJAMIENTO_COMIDAS = "sii/empresas:sii_empresas_alojamiento_comidas"
POBLACION_ESTIMADA = "observatorio_publico:poblacion_estimada"
TASA_ALOJAMIENTO_COMIDAS = "sii/derivados:sii_empresas_alojamiento_comidas_por_1000_hab"
RUBRO_J = "sii/empresas:sii_empresas_rubro_j"
RUBRO_M = "sii/empresas:sii_empresas_rubro_m"
SERVICIOS_CONOCIMIENTO = "sii/derivados:sii_empresas_servicios_conocimiento_pct"
URL_EMPRESAS = "https://www.sii.cl/sobre_el_sii/estadisticas_de_empresas.html"

DEFINICIONES = (
    (
        "sii_renta_anual_por_trabajador_ponderado",
        RENTA,
        TRABAJADORES,
        1.0,
        "Renta neta anual por trabajador ponderado del SII",
        "UF por trabajador equivalente anual",
        "UF",
        "personas",
        "Renta neta anual informada en el formulario 1887, en UF, dividida por relaciones laborales ponderadas por meses trabajados sobre 12. Ambos insumos proceden del total comunal de PUB_COMU.txt. Mide renta laboral anual por relación equivalente de año completo, no productividad ni ingreso de residentes. Para una media mensual habría que dividir además por 12.",
    ),
    (
        "sii_primeras_inscripciones_por_100_empresas",
        INSCRIPCIONES,
        EMPRESAS,
        100.0,
        "Primeros inicios de actividades de primera categoría por cada 100 empresas",
        "contribuyentes por 100 empresas",
        "contribuyentes",
        "empresas",
        "Cien por contribuyentes con primer inicio de actividades de primera categoría dividido por el stock de empresas SII de la misma comuna y año comercial. Compara un flujo anual con un stock tributario. Los universos no son idénticos y no es un porcentaje de empresas nuevas que siguen activas ni una tasa de supervivencia empresarial.",
    ),
    (
        "sii_empresas_alojamiento_comidas_por_1000_hab",
        ALOJAMIENTO_COMIDAS,
        POBLACION_ESTIMADA,
        1000.0,
        "Empresas de alojamiento y comidas por cada 1.000 habitantes",
        "empresas por 1.000 habitantes",
        "empresas",
        "personas",
        "Mil por el número de empresas del rubro I del SII, actividades de alojamiento y de servicio de comidas, dividido por la población estimada del INE vía Observatorio Público. Ambos insumos corresponden al mismo CUT y año. Aproxima intensidad de servicios vinculados a visitantes y redes externas, con domicilio tributario y demanda local de restaurantes.",
    ),
)


def _valor_unico(filas: list[dict[str, str]], unidad: str) -> float | None:
    """Rechazar reservas, duplicados, unidades incompatibles y valores no finitos."""
    if len(filas) != 1 or filas[0].get("Unidad") != unidad:
        return None

    return valor_insumo(filas[0])


def _agrupar_insumos(
    filas: list[dict[str, str]],
) -> dict[tuple[str, str, str], list[dict[str, str]]]:
    """Agrupar insumos con CUT y año comercial coincidente con el período anual."""
    insumos: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for fila in filas:
        periodo, codigo = fila["Periodo"], fila["CUT homologado"]
        if (
            codigo != "NaN"
            and periodo.isdigit()
            and len(periodo) == 4
            and fila.get("Año") == periodo
        ):
            insumos[fila["ID Clasificación"], codigo, periodo].append(fila)

    return insumos


def _fila_cociente(
    clasificaciones: Clasificaciones,
    definicion: tuple[str, str, str, float, str, str, str, str, str],
    insumos: dict[tuple[str, str, str], list[dict[str, str]]],
    codigo: str,
    periodo: str,
    urls: list[str],
) -> dict[str, str]:
    """Calcular un cociente y registrar sus insumos, período y procedencia."""
    (
        identificador,
        numerador,
        denominador,
        factor,
        nombre,
        unidad,
        unidad_n,
        unidad_d,
        descripcion,
    ) = definicion
    filas_n = insumos.get((numerador, codigo, periodo), [])
    filas_d = insumos.get((denominador, codigo, periodo), [])
    valor_n = _valor_unico(filas_n, unidad_n)
    valor_d = _valor_unico(filas_d, unidad_d)
    poblacional = denominador == POBLACION_ESTIMADA
    if poblacional and valor_n is not None and valor_n < 0:
        valor_n = None

    valor = calcular_cociente(valor_n, valor_d, factor)

    notas = f"Numerador: {numerador} = {valor_n}. Denominador: {denominador} = {valor_d}. Factor: {factor}. CUT: {codigo}. Año comercial: {periodo}."
    if poblacional:
        notas += f" Año de la población estimada: {periodo}."

    for fila in (*filas_n, *filas_d):
        if fila.get("Estado") == "cero_por_cierre":
            notas += f" {fila['ID Clasificación']}: {fila['Notas']}"

    nueva = fila_derivada((filas_n or filas_d)[0])
    nueva.update(
        {
            "ID Indicador": identificador,
            "ID Clasificación": f"sii/derivados:{identificador}",
            "Conjunto de datos": "sii/derivados",
            "Variable": nombre,
            "Descripción": descripcion,
            "Subsistema": "Sociedad" if poblacional else "Economía",
            "Categoría": "NaN",
            "Sentido": "neutro",
            "Nombre ICC": "NaN",
            "Grupo de revisión": "NaN",
            "Comentarios de clasificación": "NaN",
            "En estudio 2016": "false",
            "Valor": "NaN" if valor is None else str(valor),
            "Unidad": unidad,
            "Estado": "calculado" if valor is not None else "insumos_no_validos",
            "Fuente": "SII e INE vía Observatorio Público, elaboración"
            if poblacional
            else "SII, elaboración sobre estadísticas tributarias",
            "URL Fuente": " | ".join(urls),
            "URL Institución": URL_EMPRESAS,
            "Notas": notas,
        }
    )
    nueva.update(anotaciones_csv(clasificaciones, "sii/derivados", identificador))
    return nueva


def _servicios_conocimiento(
    insumos: dict[tuple[str, str, str], list[dict[str, str]]],
    clasificaciones: Clasificaciones,
) -> list[dict[str, str]]:
    """Sumar rubros J y M únicos y dividirlos por el stock empresarial del mismo año."""
    claves = (RUBRO_J, RUBRO_M, EMPRESAS)
    territorios = sorted({(c, p) for k, c, p in insumos if k in claves})
    urls = sorted(
        {
            f["URL Fuente"]
            for (k, _, _), grupo in insumos.items()
            if k in claves
            for f in grupo
        }
    )
    resultado = []
    for codigo, periodo in territorios:
        grupos = [insumos.get((k, codigo, periodo), []) for k in claves]
        valores = [_valor_unico(g, "empresas") for g in grupos]
        j, m, total = valores
        valor = None
        if (
            j is not None
            and m is not None
            and total is not None
            and min(j, m) >= 0
            and total > 0
            and j + m <= total
        ):
            valor = 100 * (j + m) / total

        nueva = fila_derivada(next(g[0] for g in grupos if g))
        nueva.update(
            {
                "ID Indicador": SERVICIOS_CONOCIMIENTO.split(":", 1)[1],
                "ID Clasificación": SERVICIOS_CONOCIMIENTO,
                "Conjunto de datos": "sii/derivados",
                "Variable": "Empresas de servicios intensivos en conocimiento",
                "Descripción": "Porcentaje de empresas de los rubros J, Información y comunicaciones, y M, Actividades profesionales, científicas y técnicas, sobre el total comunal de empresas SII del mismo año comercial.",
                "Valor": "NaN" if valor is None else str(valor),
                "Unidad": "%",
                "Estado": "calculado" if valor is not None else "insumos_no_validos",
                "Subsistema": "Innovación",
                "Categoría": "NaN",
                "Sentido": "neutro",
                "Nombre ICC": "NaN",
                "Grupo de revisión": "NaN",
                "Comentarios de clasificación": "NaN",
                "En estudio 2016": "false",
                "Fuente": "SII, elaboración sobre estadísticas tributarias",
                "URL Fuente": " | ".join(urls),
                "URL Institución": URL_EMPRESAS,
                "Notas": f"Fórmula: 100 × ({RUBRO_J} + {RUBRO_M}) / {EMPRESAS}. Empresas J: {j}. Empresas M: {m}. Total: {total}. CUT: {codigo}. Año comercial: {periodo}.",
            }
        )
        nueva.update(
            anotaciones_csv(
                clasificaciones,
                "sii/derivados",
                SERVICIOS_CONOCIMIENTO.split(":", 1)[1],
            )
        )
        for grupo in grupos:
            for fila in grupo:
                if fila.get("Estado") == "cero_por_cierre":
                    nueva["Notas"] += f" {fila['ID Clasificación']}: {fila['Notas']}"

        resultado.append(nueva)

    return resultado


def indicadores_sii(
    filas: list[dict[str, str]], clasificaciones: Clasificaciones
) -> list[dict[str, str]]:
    """
    Obtener cocientes laborales, empresariales y de servicios a partir del SII.

    Parameters
    ----------
    filas : list of dict
        Observaciones homologadas. Solo se enlazan CUT y períodos anuales iguales.
    clasificaciones : dict
        Registro manual. Aplica las categorías y sentidos aprobados, manteniendo
        los insumos originales sin modificaciones.

    Returns
    -------
    list of dict
        Cocientes con numerador, denominador y procedencia documentados en Notas.
        Un insumo ausente, reservado, repetido o con unidad incompatible produce NaN.
        Los denominadores no positivos producen NaN, sin convertir reservas en cero.
    """
    insumos = _agrupar_insumos(filas)
    resultado = []
    for definicion in DEFINICIONES:
        numerador, denominador = definicion[1:3]
        urls = sorted(
            {
                fila["URL Fuente"]
                for fila in filas
                if fila["ID Clasificación"] in (numerador, denominador)
            }
        )
        territorios = sorted(
            {
                (codigo, periodo)
                for clave, codigo, periodo in insumos
                if clave in (numerador, denominador)
            }
        )
        for codigo, periodo in territorios:
            resultado.append(
                _fila_cociente(
                    clasificaciones, definicion, insumos, codigo, periodo, urls
                )
            )

    if SERVICIOS_CONOCIMIENTO in clasificaciones or any(
        k in (RUBRO_J, RUBRO_M) for k, _, _ in insumos
    ):
        resultado.extend(_servicios_conocimiento(insumos, clasificaciones))

    return resultado
