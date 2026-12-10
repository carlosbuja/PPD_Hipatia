# Bitácora de Incidencias Humano–IA en la Fase 1 (Paso de Python a C++17 Secuencial)

> [!NOTE]
> Documento de apoyo para defensa oral generado a partir de [`ai_engineering_log.md`](../../.agents/logs/ai_engineering_log.md) y [`B1_portabilidad_cpp.md`](B1_portabilidad_cpp.md).

**Contexto rápido para el tribunal:** En la **Fase 1 (Bloque 1)** tradujimos y optimizamos en C++17 monohilo los tres módulos físicos de Hipatia (`View`, `Rad` y `Thermal`), logrando aceleraciones de entre **`1,8×` y `24,4×`** con **`19/19` validaciones superadas**. Durante el proceso aparecieron dos tipos de problemas: **de usuario/entorno** (cuotas, cambio entre dos PCs y límites de hardware) y **de los propios modelos de IA** (detalles numéricos finos, compilación estricta y diseño de tests).

---

## 1. Problemas originados por el usuario, las cuotas o el entorno de trabajo

> *(Nota previa de la Fase 0 de arranque: antes de tocar C++, ya se habían corregido cuatro tropiezos de puesta en marcha en WSL2: una descarga partida en ZIPs de Google Drive incompleta/mezclada a la que le faltaban archivos `.py`, una subcarpeta `Reto/` anidada, ficheros basura `:Zone.Identifier` arrastrados desde Windows y un fallo de subida a GitHub por falta de clave SSH que se resolvió autenticando por HTTPS con `gh`).*

Ya dentro de la **Fase 1**, las incidencias del lado humano y del entorno fueron tres:

1. **Límite de cuota en Claude y uso inicial de modelos con alias antiguos (`Hito 1.1`):**
   - **Qué ocurrió:** Al arrancar `View`, teníamos agotada/restringida la cuota de tokens de Claude y en las primeras delegaciones se usaron alias genéricos antiguos (`pro` y `flash`).
   - **Solución:** Al cerrar el Hito 1.1 auditamos y actualizamos las reglas del proyecto ([`AGENTS.md`](../../AGENTS.md) y [`B5_metodologia_experimentacion_e_ia.md`](B5_metodologia_experimentacion_e_ia.md)) para prohibir tanto Claude como los alias heredados, fijando exclusivamente modelos Gemini de última generación (`Orchestrator Carbon` y familia `Gemini 4`) según la dificultad de cada tarea.
2. **Fricciones al trabajar a caballo entre dos ordenadores (PC-Casa y PC-Lab):**
   - **Qué ocurrió:** Al alternar entre el AMD Ryzen de Casa y el Intel i5 del Laboratorio aparecieron tres pequeños desajustes: las carpetas de compilación con detectores de memoria (`cpp/build-sanitize/`) no estaban inicialmente ignoradas en Git, en la raíz del PC-Lab quedó olvidado un archivo vacío llamado `python`, y algunas tablas de la memoria tenían rutas locales que solo existían en uno de los dos PCs.
   - **Solución:** Se blindó [`.gitignore`](../../.gitignore) con `cpp/build-*/`, se limpió el archivo residual antes de perfilar `Rad` y se normalizaron todas las referencias a rutas relativas portables.
3. **Techo de memoria RAM (`7,7 GiB`) en WSL2 de PC-Casa al probar el barrio gigante `xlarge` (`Hito 1.3`):**
   - **Qué ocurrió:** En el cierre de `Thermal`, lanzar los tres módulos juntos en escala `xlarge` ($11.328$ celdas $\times$ $21.242$ direcciones de cielo) superaba los `7,7 GiB` de RAM asignados a WSL2 en Casa y habría colgado el proceso por falta de memoria (*Out Of Memory*).
   - **Solución:** En vez de forzar la máquina a ciegas, validamos el simulador completo (`View + Rad + Thermal`) con **`19/19 OK`** hasta tamaño `large`, y certificamos `Thermal` en `xlarge` (`3.050` muros) de forma independiente contra el validador oficial (**`10/10 OK`**), dejando la prueba conjunta `xlarge` reservada para la RAM del laboratorio.

---

## 2. Problemas técnicos y numéricos de los propios modelos de IA (y cómo se cazaron)

### En el Hito 1.1 — `Hipatia View` (Geometría y visibilidad)
1. **Primera versión funcional pero "sucia" en tiempos y defensas (cazada en revisión crítica):**
   - **El fallo del modelo:** La primera implementación del agente desarrollador acertaba los cálculos, pero tenía tres puntos débiles: cargaba/compilaba la librería C++ en un punto que podía contaminar el cronómetro oficial (`execute_models`), le faltaban un par de comprobaciones defensivas por si entraban datos desordenados o demasiado grandes, y no guardaba la geometría plana en memoria para que el siguiente módulo (`Rad`) la aprovechara sin repetir conversiones.
   - **Corrección:** El orquestador revisó el código línea a línea, movió la carga de la librería fuera de la zona cronometrada, añadió las guardas de seguridad (`rc=-8` y `rc=-9`) y dejó una caché compartida sin copias entre `View` y `Rad`.
2. **Esquinas desordenadas al leer los paneles urbanos:**
   - **El fallo potencial:** Cada celda en Python guarda dos listas de puntos: `.vertices` (puntos desordenados de los triángulos internos) y `perimeter_polygon.coordinates` (el contorno recorrido en orden). Usar `.vertices` habría generado polígonos retorcidos.
   - **Corrección:** El agente de perfilado forzó la lectura por el perímetro ordenado antes de exportar los datos a C++.
3. **Diferencia entre Python y C++ al calcular ángulos negativos en paredes verticales:**
   - **El fallo numérico:** La operación "resto de división" (`%`) con ángulos negativos no da el mismo signo en C++ (`fmod`) que en Python. En fachadas verticales, un redondeo minúsculo al calcular la tangente se multiplicaba y alteraba la línea del horizonte; además, el menor cambio al desempatar rayos cambiaba qué edificio se veía.
   - **Corrección:** Se programó en C++ la misma fórmula de resto que usa Python (`py_fmod`) y el mismo criterio de ordenación estable, acertando los **`3.231.312` rayos con `0` discrepancias**.

### En el Hito 1.2 — `Hipatia Rad` (Radiación solar y rebotes de luz)
4. **Choque del compilador C++17 con librerías matemáticas escritas en C antiguo:**
   - **El fallo:** Al exigir compilación estricta sin un solo aviso (`-std=c++17 -Werror`), las cabeceras de OpenBLAS/LAPACKE fallaban porque usan un tipo de número complejo propio de C99 (`_Complex`) que C++17 rechaza.
   - **Corrección:** Se definieron macros de compatibilidad en [`CMakeLists.txt`](../../cpp/CMakeLists.txt) para traducir esos tipos complejos a estructuras estándar, compilando con `0` avisos.
5. **Multihilo "oculto" dentro de OpenBLAS que falseaba la prueba secuencial:**
   - **El fallo:** Al llamar a rutinas algebraicas de OpenBLAS, la librería intenta abrir varios hilos de CPU por su cuenta. Dejarlo así en la Fase 1 habría sido hacer trampa involuntaria al medir el rendimiento de "1 solo hilo".
   - **Corrección:** Se bloqueó explícitamente a un único hilo tanto desde el entorno de Python (`OPENBLAS_NUM_THREADS=1`) como desde dentro del código C++ (`openblas_set_num_threads(1)`).
6. **Cuatro micro-desviaciones entre números de 32 y 64 bits y orientación de matrices:**
   - **El fallo:** Al comparar C++ contra NumPy aparecieron cuatro sutilezas: (a) no redondear los vectores normales de las paredes a `32 bits` (`float`) cambiaba en horas de sol muy rasante si una fachada contaba como soleada o en sombra; (b) en el modo angular había que usar `acos` directo para respetar tres empates geométricos; (c) en el modelo de cielo de Perez había que redondear las entradas igual que NumPy para no salirse del margen de `0,0001 W/m²`; y (d) LAPACKE lee las matrices por columnas (estilo Fortran) mientras C++ las guarda por filas, lo que podía provocar transposiciones ocultas.
   - **Corrección:** Se replicó el redondeo exacto de entrada de Python y se operó directamente por columnas en LAPACKE, logrando **`0` errores en horas de sol**.

### En el Hito 1.3 — `Hipatia Thermal` (Inercia térmica hora a hora)
7. **Falsa alarma en un test escrito por la propia IA desarrolladora:**
   - **El fallo del modelo:** El agente que programó `Thermal` creó un test automático en [`test_thermal_sanitize.cpp`](../../cpp/tests/test_thermal_sanitize.cpp) para verificar la radiación infrarroja, y el test parecía dar error. La causa no era un fallo del simulador, sino del propio test: como el bucle térmico se detiene cuando la temperatura varía menos de un `0,05 %`, el test estaba comparando la temperatura recién actualizada (última vuelta) con la radiación calculada en la vuelta inmediatamente anterior.
   - **Corrección:** Se detectó ese desfase de una vuelta y se añadió al test una segunda comprobación forzando convergencia total (`1e-13`), demostrando que el álgebra C++ cuadraba hasta la treceava cifra decimal (`3,4e-13`).
8. **Peligro de alterar el número de iteraciones al reordenar sumas y restas:**
   - **El fallo potencial:** `Thermal` encadena `8.761` pasos horarios donde cada hora depende de las `100` anteriores y exige una precisión de una cienmillonésima (`1e-8`). En coma flotante, `(a - b) - c` no redondea igual el último bit que `a - (b + c)`; si la IA reorganizaba las operaciones al fusionar bucles para ir más rápido, podía cambiar una sola iteración en enero y arrastrar error el resto del año.
   - **Corrección:** Se fusionaron las 6 pasadas de Python en una sola lectura rápida de memoria, pero manteniendo con paréntesis exactamente el mismo orden de sumas y restas del original, logrando **`0` diferencias en el contador de iteraciones en todo el año**.

---

## 3. Conclusión clave para cerrar en la defensa

Esta bitácora demuestra que **la IA multiplica la velocidad de programación en C++, pero no sustituye el método de ingeniería**: separar al **agente desarrollador** de un **agente verificador independiente** (con detectores de memoria `ASAN/UBSAN`, micro-snapshots por función y los `19/19` tests oficiales) fue lo que permitió cazar a tiempo hilos ocultos de librerías, cargas dentro del cronómetro, falsos fallos en tests y redondeos de última cifra decimal antes de dar por bueno el Bloque 1.
