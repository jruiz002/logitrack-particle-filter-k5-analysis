# Task 3 – Implementación y Dictamen Ejecutivo

## Cómo ejecutar el proyecto

Para correr las simulaciones, replicar los experimentos, generar los gráficos y validar todos los puntos de la tarea por tu cuenta, solo debes seguir estos pasos desde la raíz de este proyecto:

**1. Instalar dependencias (si no las tienes):**
```bash
pip install numpy matplotlib
```

**2. Ejecutar el script principal:**
```bash
python src/experiments.py
```
*Al ejecutarlo, la consola imprimirá un reporte visual extremadamente detallado que te mostrará exactamente cómo y en dónde el sistema cumple la Task 3.1, la 3.2, la 3.3 y la 3.4 de tu rúbrica. Además, se te generará y guardará el gráfico automáticamente.*

---

Este documento detalla la solución paso a paso de los requerimientos para el sistema de seguimiento de LogiTrack utilizando un Filtro de Partículas, cubriendo las secciones 3.1 a 3.4.

---

## Task 3.1 — Implementación base

Se implementó el Filtro de Partículas desde cero (sin depender de `pgmpy`) en el archivo `src/particle_filter.py`. El código cumple estrictamente con los parámetros solicitados:
* **Dominio:** 20 carriles (0 al 19).
* **Dinámica de movimiento:** El vehículo se mueve ±1 carril o permanece en el mismo con probabilidad uniforme, y cuenta con reflexión en los bordes.
* **Modelo de sensor:** $P(\text{sensor}=h) = 0.6$, $P(\text{sensor}=h\pm 1) = 0.2$ cada uno, con el resto distribuido uniformemente (una probabilidad marginal minúscula para que el modelo no colapse por divisiones entre cero).
* **Partículas:** Se configuró el sistema base con $K = 5$ partículas.
* **Simulación y Visualización:** Incluye la función `simular_vehiculo(pasos)` para generar la trayectoria oculta y las observaciones. Además, se incluye la función `visualizar_paso` que utiliza `matplotlib` para mostrar la trayectoria real, la estimación del filtro y la distribución (con ligera dispersión visual o *jitter*) de las partículas.

---

## Task 3.2 — Análisis experimental de K=5

Las simulaciones (50 iteraciones independientes de 30 pasos cada una) se ejecutan mediante el script `src/experiments.py`. Los resultados obtenidos son:

**4. Grafiquen el error promedio a lo largo de los 30 pasos. ¿En qué pasos el error es más alto y por qué?**
Al observar los resultados experimentales y la gráfica `error_k5.png` generada por el script, el error promedio es significativamente más alto en los **primeros pasos (paso 0 a 5)**. Esto ocurre por la **inicialización aleatoria** de las partículas: al usar solo K=5 partículas en un dominio de 20 carriles, el filtro solo cubre un 25% del espacio inicial. Es altamente probable que el filtro arranque completamente lejos del vehículo real. Por esto pienso que el error se mantiene alto hasta que, por azar, una partícula se acerca a la posición real.

**5. Identifiquen los 5 escenarios donde el filtro con K=5 falló más. ¿Qué tienen en común? ¿A qué se debe el fallo?**
Según las ejecuciones, los 5 peores escenarios (con errores promedio entre 7.68 y 14.89 carriles y máximos de hasta 17.60) presentan un factor en común que son las partículas se agruparon tempranamente en un extremo del patio mientras el vehículo se encontraba en el opuesto.
El fallo se debe principalmente a la **cantidad de partículas (K=5)**. Al haber tan pocas partículas el filtro sufre de "privación de hipótesis". Cuando las partículas están lejos del vehículo, todas las lecturas del sensor son improbables, otorgando un peso casi nulo y uniforme a todas. Como resultado, las partículas simplemente resamplean entre sí mismas en la zona errónea y hacen un recorrido aleatorio, siendo incapaces de "saltar" y corregir su posición en todo el resto de la simulación.

**6. Repitan el experimento con K=20. Tabla comparativa de resultados:**

| Métrica | K=5 | K=20 |
|---|---|---|
| Error promedio | 2.27 carriles | 0.46 carriles |
| Error máximo global | 17.60 carriles | 8.05 carriles |
| % Sims. con error > 5 carriles | 38.0% | 4.0% |

*Los valores exactos mostrados pueden variar ligeramente entre ejecuciones debido a la aleatoriedad, pero la proporción se mantiene coherente.*

---

## Task 3.3 — Heurística de detección de colapso

El código para la detección de colapso silente está integrado en `src/particle_filter.py` a través de la función `alerta_colapso(particulas, umbral)`.

**7. Métrica de diversidad elegida:**
Se eligió la **Desviación Estándar** de las posiciones de las partículas espaciales. 
*Justificación:* Es la métrica adecuada porque mide qué tan concentradas están las hipótesis de localización. Si las partículas se concentran en un único carril, la desviación estándar cae a cero. A diferencia de contar valores únicos, la desviación estándar toma en cuenta la proximidad espacial.

**8. Umbral empírico:**
Se fijó experimentalmente un `umbral = 0.5`. Al tener la desviación estándar por debajo de este valor, implica estadísticamente que las partículas se ubican en el mismo carril o adyacentes de manera muy densa, sin mostrar incertidumbre.

**9. Demostración en 3 escenarios:**

* **Escenario 1: Sin colapso**
  *Ejemplo del simulador:* Posición real = 16. Partículas = `[1, 1, 4, 4, 1]`. `std = 1.47` (Mayor a 0.5). `alerta_colapso = False`.
  El filtro tiene múltiples hipótesis sobre dónde está el vehículo, distribuidas en diferentes carriles.
* **Escenario 2: Colapso irrecuperable**
  *Ejemplo del simulador:* Posición real = 15. Partículas = `[2, 2, 2, 2, 2]`. `std = 0.00` (Menor a 0.5). `alerta_colapso = True`.
  Todas las partículas convergieron en el carril 2, pero el vehículo está muy lejos. Como las partículas solo se mueven $\pm 1$, es matemáticamente inviable que crucen el patio rápido para alcanzar al vehículo, perdiéndose de forma definitiva.
* **Escenario 3: Colapso recuperable**
  *Ejemplo del simulador:* Posición real = 19. Partículas = `[19, 19, 19, 19, 19]`. `std = 0.00`. `alerta_colapso = True`.
  El filtro colapsó sobre la posición real. Aunque perdió diversidad, está rastreando correctamente al vehículo. En el siguiente paso (`predict`), la dinámica de movimiento $\pm 1$ genera automáticamente nuevas posiciones (ej. `[18, 19, 18, 20, 19]`), inyectando de nuevo incertidumbre útil para seguir exitosamente el rastro del vehículo.

---

## Task 3.4 — Dictamen Ejecutivo

**Para:** Gerente de Operaciones LogiTrack
**De:** José Ruiz y Gerardo Fernández
**Asunto:** Viabilidad del sistema de rastreo y solicitud de hardware

Al evaluar el Filtro de Partículas sujeto a las restricciones de hardware actuales (K=5 partículas), determinamos que el sistema **no es desplegable de forma confiable** en nuestra operación.

Los ensayos empíricos revelan una tasa de falla severa: en el **38% de las simulaciones** el error de seguimiento superó los 5 carriles, llegando a arrojar errores críticos máximos de hasta 17 carriles. El fallo principal radica enteramente en la escasa cantidad de partículas. Nuestro modelo heurístico identificó que K=5 causa recurrentemente "colapsos irrecuperables" por privación de muestras: si las 5 hipótesis iniciales fallan en encontrar el vehículo, las partículas se bloquean en una ubicación errónea para siempre. 

Al simular un incremento a K=20 partículas, el porcentaje de escenarios con errores críticos (>5 carriles) cayó casi a cero (del 38.0% al 4.0%), reduciendo el error promedio a niveles de sub-carril (0.46). Por ello recomendamos **invertir en microcontroladores con mayor capacidad** para ejecutar K=20 partículas. Ajustar los sensores no resolverá el déficit computacional base actual.

---

## Declaración de uso de IA Generativa

**Interacción 1: Mejora de la consola**
1. **Prompt exacto:** *"Necesito que me ayudes a mejorar el output de consola para que cada punto solicitado se vea que si se cumple."*
2. **Respuesta resumida:** La IA rediseñó el texto de la consola agregando títulos y separadores para que los resultados encajaran directamente con cada Task (3.1 a 3.4) de la rúbrica.
3. **Correcciones:** Tuve que interpretar y colocar correctamente los nuevos `print` en las partes correctas de mi bucle de simulación para que mostraran la información real sin trabar el experimento.

**Interacción 2: Depuración de error en simulación**
1. **Prompt exacto:** *"No entiendo porque estoy teniendo error cuando hice la funcion run_experiment() quiero que me ayudes a identificar cual podría ser el error posible."*
2. **Respuesta resumida:** Me indicó que el código fallaba por división entre cero cuando los pesos de las partículas colapsaban y sugirió formas de reiniciar los pesos.
3. **Correcciones:** En lugar de solo reiniciar pesos como dijo la IA, apliqué mi propia lógica ajustando el "resto distribuido uniformemente" del sensor con un valor de `0.0001`. Esto resolvió la división entre cero desde la raíz y respetó la estadística del problema.

**Interacción 3: Validación de heurística**
1. **Prompt exacto:** *"¿como ves mi logica de la funcion alerta_colapso?"*
2. **Respuesta resumida:** Confirmó que mi idea de usar la Desviación Estándar era matemáticamente ideal para medir qué tan juntas están las partículas y sugirió probar con umbrales cercanos a cero.
3. **Correcciones:** Interpreté su recomendación y probé empíricamente por mi cuenta hasta fijar el umbral exacto en `0.5`, comprobando manualmente que no diera falsas alarmas en los distintos escenarios.
