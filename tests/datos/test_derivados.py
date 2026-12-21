"""Verificar lectura numérica y cocientes compartidos por los indicadores derivados."""

import pytest

from recoleccion_datos.preparacion._derivados import calcular_cociente, valor_insumo


@pytest.mark.parametrize(
    "valor,esperado",
    [
        ("1.234,5", 1234.5),
        ("0", 0.0),
        ("-1", -1.0),
        ("*", None),
        ("texto", None),
        ("inf", None),
        ("NaN", None),
    ],
)
def test_lectura_conserva_numeros_y_ausencias(
    valor: str, esperado: float | None
) -> None:
    """Preservar números observados y rechazar reservas, texto y valores no finitos."""
    assert valor_insumo({"Valor": valor, "Estado": "publicado"}) == esperado


@pytest.mark.parametrize("estado", ["reservado", "reservado_o_sin_dato", "sin_dato"])
def test_reserva_prevalece_sobre_el_valor(estado: str) -> None:
    """Conservar la ausencia cuando la fuente reserva un número aparente."""
    assert valor_insumo({"Valor": "10", "Estado": estado}) is None


def test_estados_invalidos_se_pueden_especificar() -> None:
    """Permitir que cada derivado rechace estados propios de sus insumos."""
    fila = {"Valor": "10", "Estado": "insumos_no_validos"}
    assert valor_insumo(fila) == 10
    assert valor_insumo(fila, estados_invalidos=("insumos_no_validos",)) is None


@pytest.mark.parametrize(
    "numerador,denominador,esperado",
    [
        (4.0, 2.0, 200.0),
        (0.0, 2.0, 0.0),
        (-1.0, 2.0, -50.0),
        (None, 2.0, None),
        (2.0, None, None),
        (2.0, 0.0, None),
        (2.0, -1.0, None),
        (float("inf"), 2.0, None),
        (2.0, float("nan"), None),
        (1e308, 1e-308, None),
    ],
)
def test_cociente_exige_denominador_positivo_y_resultado_finito(
    numerador: float | None, denominador: float | None, esperado: float | None
) -> None:
    """Calcular la razón y conservar las ausencias sin decidir el signo del numerador."""
    assert calcular_cociente(numerador, denominador, 100) == esperado
