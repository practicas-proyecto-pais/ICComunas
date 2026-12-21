# Recolección de datos para el ICC

Esta sección descarga datos públicos, los reúne por comuna y prepara los archivos de entrada del ICC y los atributos para caracterizar las comunas. Conserva los valores, períodos y fuentes originales, junto con las decisiones de clasificación del estudio.

## Cómo ejecutar la extracción

Desde la raíz del repositorio, instala las dependencias una vez y ejecuta la recolección indicando un único año:

```powershell
uv sync
uv run python recoleccion_datos 2024
```

Se necesita conexión a internet y `uv`. Para leer los informes de transparencia y los archivos comprimidos de matrícula, también deben estar disponibles `pdftotext` y `tar` con soporte RAR.

## Resultados

Los resultados se guardan en `data/extracciones/{año}/`:

| Archivo | Contenido y uso |
|---|---|
| `matriz_completa.csv` | Observaciones recopiladas, incluidos los datos que no pasan al ICC. Permite revisar valores, períodos, clasificación y procedencia. |
| `matriz_icc.csv` | Indicadores con clasificación apta para cargar como fuente externa del ICC. La selección para el cálculo final se realiza en el análisis posterior. |
| `configuracion.json` | Año solicitado, clasificación utilizada, estado de cada fuente, ausencias y exclusiones. Consúltalo si faltan datos. |
| `datos_comunas.json` | Atributos seleccionados para describir las comunas y complementar el clustering. |
| `datos_comunas.procedencia.json` | Período, unidad, fuente y URL de los atributos comunales, junto con sus limitaciones. |

La cobertura puede ser incompleta. Las ausencias se conservan como `NaN` en CSV y `null` en JSON, sin imputar valores ni extrapolar cifras regionales.

## Fuentes y forma de extracción

| Fuente | Qué aporta y cómo se obtiene |
|---|---|
| Censo 2024, INE | Se descargan las bases de personas y viviendas y su diccionario. Se agregan por comuna para obtener población, viviendas, ocupaciones y atributos demográficos. Corresponde exclusivamente a 2024. |
| SII | Se descargan estadísticas de empresas y ciclo de vida. Se extraen totales comunales y por rubro, trabajadores, rentas e inicios de actividades. Las tasas utilizan datos de la misma comuna y año. |
| Observatorio Público | Se consulta su catálogo y se descargan las series comunales seleccionadas de educación, seguridad, salud, vivienda, servicios y otras materias. Se conserva la institución que produjo cada indicador. |
| CASEN, Ministerio de Desarrollo Social y Familia | Se obtienen mediante Observatorio Público las estimaciones comunales oficiales de pobreza por ingresos y multidimensional, con los porcentajes e intervalos publicados. |
| SINIM, SUBDERE | Se descargan las tablas municipales distribuidas por Observatorio Público y se selecciona el año solicitado para finanzas, planificación y gestión. |
| CPLT | Se leen informes PDF de transparencia activa y planillas de solicitudes de acceso a la información para obtener puntajes comunales y proporciones de solicitudes sin respuesta dentro de plazo. |
| SIES, Ministerio de Educación | Se descargan las bases de matrícula y se suman los registros por nivel y comuna de la sede. La ubicación corresponde al establecimiento, no a la residencia del estudiante. |
| RETC, Ministerio del Medio Ambiente | Se descargan planillas de emisiones de fuentes puntuales y residuos municipales desde su catálogo de datos abiertos. Se agregan por comuna conservando las unidades y ausencias publicadas. |
| SENAPRED | Se consultan los resultados públicos de la encuesta de factores subyacentes del riesgo. Para 2024 se utiliza la ronda 2024–2025 y se conserva el año de aplicación de cada comuna. |
| CORFO | Se extraen los proyectos comunales del informe web de InnovaChile. Para el estudio de 2024 se usa una excepción de 2023 en proyectos por cada mil empresas, con el denominador SII también de 2023. |

## Cómo modificar las decisiones del ICC

Las decisiones del ICC se encuentran en [datos_icc/clasificacion_variables.json](datos_icc/clasificacion_variables.json). Modifica las fichas en ese archivo. Al repetir la extracción se reemplazan los CSV y la configuración de salida del año solicitado.

La recolección completa los campos `Nombre` y `Descripción` ausentes o con valor `null` en `variables` y `datos_comunales`. Conserva los textos existentes y guarda los nuevos en el registro al publicar la extracción. Si para un campo pendiente no hay un único texto de origen con el mismo `ID Clasificación`, se detiene la publicación y se conservan el registro y los resultados anteriores.

1. Busca el `ID Clasificación` del indicador en `matriz_completa.csv` y localiza la misma clave en el apartado `variables` del JSON, por ejemplo `observatorio_publico:pct_profesionales`.
2. Modifica su ficha, conservando la clave identificadora y los demás campos obligatorios.
3. Guarda el JSON y vuelve a ejecutar la recolección del año para aplicar las asignaciones a los resultados.

| Campo | Qué se puede modificar |
|---|---|
| `Nombre` y `Descripción` | El rótulo del indicador y lo que mide. |
| `Subsistema` y `Categoría` | Su ubicación conceptual. La categoría debe corresponder al subsistema. |
| `Sentido` | `positivo` si un valor mayor favorece el índice, `negativo` si lo favorece uno menor, o `neutro` para información descriptiva excluida del ICC. |
| `En estudio 2016` | `true` o `false`, según su presencia en el estudio original. No determina su inclusión actual. |
| `Comentarios de clasificación` | Justificación o limitaciones de la decisión. Es opcional. |
| `Grupo de revisión` | Etiqueta opcional para revisar indicadores relacionados. No los combina ni excluye automáticamente. |

Las combinaciones admitidas son:

| Subsistema | Categorías |
|---|---|
| Economía | Mercado de Trabajo, Productividad, Dinámica Empresarial |
| Gobernanza | Proyecto de Desarrollo, Eficiencia Pública, Transparencia |
| Innovación | Ecosistema de Innovación, Capacidad de Innovación, Capital Humano Avanzado |
| Sociedad | Confianza, Movilidad Social, Apertura a Redes Externas |
| Urbanismo | Calidad de Vida, Bienes Públicos, Entorno Urbano |
| Sostenibilidad ambiental | Recursos Naturales y Ecosistemas, Emisiones y Calidad Ambiental, Transición Energética |
| Resiliencia territorial | Exposición a Riesgos, Infraestructura y Continuidad de Servicios, Capacidad de Respuesta |

En `variables`, las claves `Subsistema` y `Categoría` son obligatorias, pero admiten `null` si la asignación está pendiente. Si el subsistema es `null` o `Neutro`, la categoría debe ser `null`. El campo `Sentido` exige uno de los tres valores de la tabla y `En estudio 2016` exige un booleano. Los indicadores neutros o sin clasificación completa permanecen en la matriz completa y quedan fuera de la matriz ICC.

### Atributos comunales y otras decisiones

El apartado `datos_comunales` del mismo JSON selecciona los atributos de `datos_comunas.json`. Cada ficha requiere `Nombre`, `Descripción`, `Subsistema` y `En estudio 2016`, sin categoría ni sentido. Marcar un indicador como neutro en `variables` no lo incorpora automáticamente a este apartado.

En `excepciones_temporales` se declara para cada indicador el año del estudio, el año adyacente admitido, el motivo y, cuando corresponda, los insumos. La excepción solo se aplica si el indicador carece de observaciones del período principal en todas las comunas. Por ejemplo, la tasa de CORFO para el estudio de 2024 utiliza los proyectos y las empresas de 2023.

Los nombres y códigos territoriales se revisan en [catalogo_comunas_2024.csv](datos_icc/catalogo_comunas_2024.csv). Las equivalencias de nombres de las fuentes se registran en [equivalencias_comunas.csv](datos_icc/equivalencias_comunas.csv), únicamente cuando la correspondencia está verificada.
