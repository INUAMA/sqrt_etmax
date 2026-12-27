# sqrt_etmax

Implementación en Python de la distribución estadística **SQRT-ETmax**, utilizada ampliamente en la hidrología española para el cálculo de caudales y precipitaciones máximas según la **Norma 5.2-IC** del Ministerio de Fomento.

Este paquete está construido sobre la interfaz `scipy.stats.rv_continuous`, lo que significa que hereda toda la funcionalidad estándar de Scipy (cálculo de cuantiles, intervalos de confianza, generación de números aleatorios, etc.).

---

## Instalación

Una vez publicado en el índice PyPI, el paquete se instalará directamente con:

```bash
pip install sqrt_etmax
```

Mientras tanto, se puede instalar desde el código fuente. Clona este repositorio y ejecuta:

```bash
pip install .
```

Si vas a modificar el código, se recomienda instalarlo en modo desarrollo:

```bash
pip install -e .
```

## Uso Básico

La distribución expone una instancia global llamada `sqrt_etmax` que puede usarse directamente como cualquier otra distribución de `scipy.stats`.

### 1. Ajuste de datos y cálculo de periodos de retorno

```python
import numpy as np
from sqrt_etmax.distribution import sqrt_etmax

# 1. Datos de ejemplo (ej. serie de precipitaciones máximas anuales)
datos = np.array([45.2, 56.1, 38.9, 78.4, 62.0, 41.5, 92.3, 55.6])

# 2. Ajuste de parámetros (k, alpha)
# Puedes utilizar fit_custom() (Máxima Verosimilitud) o fit_lmoments() (L-Momentos).
# fit_lmoments() calcula los L-momentos teóricos mediante cuadratura de la PPF.

k_est, alpha_est = sqrt_etmax.fit_custom(datos)
print(f"Parámetros ajustados -> k: {k_est:.4f}, alpha: {alpha_est:.4f}")

# 3. Crear un objeto congelado ("frozen") con los parámetros ajustados
dist = sqrt_etmax.freeze_params(k_est, alpha_est)

# 4. Calcular el cuantil para un Periodo de Retorno (T)
T = 100
probabilidad_no_excedencia = 1 - (1 / T)
valor_T100 = dist.ppf(probabilidad_no_excedencia)

print(f"Precipitación para T={T} años: {valor_T100:.2f} mm")
```

### 2. Comparar dos ajustes sobre la misma serie

Para comparar los métodos, ajusta ambos a los mismos datos y calcula
los cuantiles para las mismas probabilidades de no excedencia. Cada
columna corresponde a un periodo de retorno de 10, 100 o 1000 años.

```python
import numpy as np
from sqrt_etmax import sqrt_etmax

# Serie sintética de máximos anuales de precipitación (mm)
rng = np.random.default_rng(42)
datos = rng.gamma(shape=5, scale=15, size=50)
periodos = np.array([10, 100, 1000])
probabilidades = 1 - 1 / periodos

ajustes = {
    "L-momentos": sqrt_etmax.fit_lmoments(datos),
    "Máxima verosimilitud": sqrt_etmax.fit_custom(datos),
}
print("T (años):", periodos)
for nombre, (k, alpha) in ajustes.items():
    modelo = sqrt_etmax.freeze_params(k, alpha)
    print(nombre, " (mm): ", modelo.ppf(probabilidades).round(2), sep="")
```

Usa `fit_lmoments()` para reproducir los dos primeros L-momentos de la
muestra. El método busca `k` numéricamente y calcula `alpha` a partir
del primer L-momento. Usa `fit_custom()` si el criterio es la máxima
verosimilitud: el ajuste usa Nelder-Mead y tiene en cuenta la masa
puntual en cero. Con solo 50 máximos anuales, los cuantiles de 100 y
1000 años son extrapolaciones, no valores observados.

## Muestras para los métodos de ajuste

`fit_custom()` y `fit_lmoments()` comparten la normalización y
validación de las muestras. Aceptan listas y arrays que se convierten
internamente a un array de tipo float.

La muestra debe ser unidimensional, contener al menos dos observaciones
reales, finitas y no negativas, y tener al menos dos valores distintos.

Se permiten ceros junto con valores positivos. Se rechazan las muestras
constantes, incluidas las formadas únicamente por ceros, los números
complejos y las observaciones enmascaradas. Un array enmascarado cuya
máscara sea completamente falsa se acepta.

Los datos originales del usuario permanecen sin modificaciones.
La validación no elimina observaciones ni aplana matrices para
hacerlas pasar por muestras unidimensionales.

Las entradas inválidas producen `ValueError` antes del ajuste numérico.
Superar la validación no garantiza que el ajuste sea viable o converja.

### Intervalo de búsqueda de L-momentos

`fit_lmoments()` busca el parámetro `k` entre `0.001` y `50000`.
El L-ratio muestral debe situarse estrictamente entre los valores
calculados numéricamente en esos extremos.

Cuando no cumple esta condición, se lanza `RuntimeError` indicando
el L-ratio observado, el rango numérico calculado y los límites
de búsqueda de `k`.

Este diagnóstico describe una limitación del procedimiento numérico;
por sí solo no demuestra incompatibilidad con toda la familia
SQRT-ETmax. La ampliación del intervalo requiere evaluar también
la precisión de la cuadratura utilizada.

## Parametrización y masa en el origen

La API de `sqrt_etmax` utiliza `alpha` como parámetro de escala inversa.
Cuando se crea una distribución congelada, la relación con la convención de
SciPy es:

```text
scale = 1 / alpha
```

El método `freeze_params(k, alpha)` admite enteros y flotantes escalares
de Python y NumPy, que normaliza a float. Ambos parámetros deben ser
finitos y estrictamente positivos.

Se rechazan booleanos, cadenas, complejos, valores enmascarados, listas
y arrays, incluidos los arrays de dimensión cero. Los errores producen
`ValueError` e identifican el parámetro correspondiente.

También se comprueba que `scale = 1 / alpha` sea finita y estrictamente
positiva. Un `alpha` positivo demasiado pequeño puede producir una
escala infinita por desbordamiento; en ese caso se comunica el límite
de representación numérica antes de construir la distribución.

Este contrato corresponde al método de conveniencia `freeze_params`.


La función de distribución acumulada para `x >= 0` es:

```text
F(x) = exp[-k * (1 + sqrt(alpha * x)) * exp(-sqrt(alpha * x))]
```

Por tanto, el límite por la derecha en el origen es:

```text
F(0) = F(0+) = exp(-k)
```

La distribución tiene una masa de probabilidad `P(X=0)=exp(-k)`.
La CDF pública incluye esa masa: `cdf(0)=exp(-k)`, mientras que
`sf(0)=1-exp(-k)`. Los métodos `logcdf` y `logsf` calculan las
probabilidades correspondientes en escala logarítmica.

Con `loc` distinto de cero, el átomo se sitúa en `loc` y conserva
su probabilidad. `scale` no cambia esa masa. La densidad continua
y la probabilidad puntual son conceptos distintos: `pdf(0)` no
representa la masa en el origen.

```python
import numpy as np
from sqrt_etmax.distribution import sqrt_etmax

k = 2.0
alpha = 0.7
dist = sqrt_etmax.freeze_params(k, alpha)

print(f"scale = {1 / alpha:.6f}")
print(f"F(0) esperado = {np.exp(-k):.6f}")
print(f"F(0) calculado = {dist.cdf(0.0):.6f}")

# rvs reproduce la masa en el origen aproximadamente como exp(-k).
sample = dist.rvs(size=10000, random_state=42)
print(f"Fracción de ceros = {np.mean(sample == 0):.3f}")
```
### Cuantiles en el átomo

Para `loc=0`, el cuantil es exactamente cero cuando
`0 < p <= exp(-k)`. Con un desplazamiento `loc`, esas
probabilidades devuelven `loc`.

La evaluación utiliza Lambert W fuera de la zona próxima al salto.
Cerca del salto utiliza una identidad equivalente basada en la
gamma incompleta y calcula la distancia al límite mediante `log1p`
para reducir la pérdida de precisión.

La API admite probabilidades y parámetros con formas compatibles
mediante broadcasting. Las distribuciones congeladas aplican
la transformación `loc + scale * cuantil_estandarizado`.

### Log-verosimilitud mixta

`log_likelihood(data, k, alpha)` evalúa la log-verosimilitud
de una muestra con parámetros conocidos y devuelve un `float`.

Los ceros exactos aportan `-k`, correspondiente a la masa
`P(X=0) = exp(-k)`. Las observaciones positivas aportan su
log-densidad, con `loc=0` y `scale=1/alpha`.

```python
from sqrt_etmax import sqrt_etmax

valor = sqrt_etmax.log_likelihood(
    [0.0, 1.0, 4.0, 8.0],
    k=2.0,
    alpha=0.7,
)
print(valor)  # Aproximadamente -11.1723491635
```

La muestra debe ser unidimensional, no vacía, real, finita
y no negativa. Se admiten listas y arrays, observaciones
individuales y muestras constantes, incluidos todos ceros.
La función conserva los valores y el orden de la entrada.

Los parámetros `k` y `alpha` deben ser escalares enteros
o flotantes, finitos y estrictamente positivos; se rechazan
booleanos, texto y entradas no escalares. Las entradas
inválidas producen `ValueError`.

`fit_custom` utiliza el mismo cálculo de log-verosimilitud,
manteniendo su requisito de al menos dos observaciones
y dos valores distintos.

La suma de `logpdf` coincide con esta evaluación para muestras
estrictamente positivas. Cuando hay ceros, debe utilizarse
`log_likelihood`: la densidad continua no representa la masa
puntual en el origen.

## Cómo citar

Si utilizas `sqrt_etmax` en tu investigación, cita el artículo correspondiente:

> Molina-Pérez, G., et al. (pendiente de publicación). *sqrt_etmax: distribución SQRT-ETmax para Python*. Journal of Open Source Software. DOI: [pendiente]

## Ejecución de Pruebas (Tests)

El proyecto incluye una suite de pruebas unitarias basadas en `pytest` para garantizar el comportamiento correcto de las funciones matemáticas (CDF, PDF, ajustes, etc.).

Para correr las pruebas, primero instala las dependencias de desarrollo:

```bash
pip install -e .[test]
pytest tests/
```

## Contribuciones y Reporte de Errores

Si deseas contribuir al código o has encontrado algún comportamiento matemático anómalo, por favor revisa el archivo CONTRIBUTING.md para más detalles sobre cómo abrir un *Pull Request* o un *Issue*.
