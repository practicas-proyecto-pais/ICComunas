"""Decisiones de agregación que pueden compararse en sensibilidad."""

from collections.abc import Mapping
from dataclasses import dataclass

from ._tipos import Categoria, TipoTratamientoFaltantesIndices, Variable


@dataclass(frozen=True)
class ConfiguracionIndices:
    """
    Definir categorías y ponderaciones de los índices.

    Parameters
    ----------
    categorias : mapping, optional
        Categorías alternativas para un escenario. Si falta, se utiliza el nivel
        Categoría del MultiIndex.

        Se pueden incluir variables excluidas por normalización para conservar
        las categorías que quedaron sin indicadores.
    pesos_variables : mapping, optional
        Pesos relativos no negativos. Se normalizan por categoría y fuente.
    alpha : float or mapping, default=0.5
        Peso de la fuente externa por (subsistema, categoría), entre cero y uno.
        La combinación es I = alpha * I_externa + (1 - alpha) * I_encuesta.

        Valores mayores que 0.5 favorecen Externa y menores favorecen Encuesta.
    pesos_categorias : mapping, optional
        Pesos relativos de las categorías, normalizados dentro del subsistema.
    pesos_subsistemas : mapping, optional
        Pesos relativos de los subsistemas, normalizados para el índice global.
    faltantes : {'propagar', 'error'}, default='propagar'
        Mantener el índice ausente o rechazar el cálculo si faltan datos con
        peso positivo. Los pesos cero no requieren observaciones.

    Raises
    ------
    ValueError
        Si faltantes no es 'propagar' o 'error'.
    """

    # Configuración compartida por índices, recálculo y robustez
    categorias: Mapping[Variable, str] | None = None
    pesos_variables: Mapping[Variable, float] | None = None
    alpha: float | Mapping[Categoria, float] = 0.5
    pesos_categorias: Mapping[Categoria, float] | None = None
    pesos_subsistemas: Mapping[str, float] | None = None
    faltantes: TipoTratamientoFaltantesIndices = "propagar"

    def __post_init__(self) -> None:
        """Validar la política de ausencias antes de utilizar la configuración."""
        if self.faltantes not in ("propagar", "error"):
            raise ValueError("faltantes debe ser 'propagar' o 'error'.")
