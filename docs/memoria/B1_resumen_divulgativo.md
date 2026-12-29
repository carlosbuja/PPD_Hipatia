# Guía Divulgativa Integral (Bloques 0 a 5) — Reto Hipatia: de Python a Supercomputación Híbrida

> [!NOTE]
> **¿Para quién es este documento y cómo se usa?**
> Esta guía conserva la ruta histórica `B1_resumen_divulgativo.md` para no romper enlaces existentes, pero reúne **todo el proyecto de principio a fin (Bloques 0, 1, 2, 3, 4 y 5)** en un lenguaje **claro, visual y sin jerga innecesaria**. Está pensada para servir como base directa para **transcripción, resumen y preparación de la defensa oral**, separando siempre con honestidad qué está **ya medido y certificado** y qué queda **pendiente de medir en el laboratorio**.

---

## 1. ¿Qué hace exactamente Hipatia y cuáles son las dos vías del simulador?

Imagina que quieres saber cuánta luz solar recibe cada fachada de un barrio, cuánta sombra proyectan unos edificios sobre otros y a qué temperatura se ponen las paredes (tanto por fuera en la calle como por dentro de las viviendas) **hora a hora durante todo un año** (**8.760 horas**, del 1 de enero al 31 de diciembre).

Eso es **Hipatia**: un simulador físico urbano dividido en **tres módulos** organizados en **dos vías independientes** (como dos trenes que pueden circular por raíles separados):

```mermaid
flowchart LR
    subgraph Rama1["Vía 1: Geometría y Luz Solar (Onda Corta)"]
        V["1. Hipatia View\n(¿Quién ve a quién\ny cuánto cielo ve?)"] --> R["2. Hipatia Rad\n(Sol directo, luz del cielo\ny rebotes entre fachadas)"]
    end
    subgraph Rama2["Vía 2: Calor y Temperatura (Onda Larga y Muros)"]
        T["3. Hipatia Thermal\n(Temperaturas y flujos de calor\nhora a hora: 8.761 estados)"]
    end
```

1. **Vía 1 (`View` $\rightarrow$ `Rad`):** Primero estudia la geometría del barrio para averiguar qué partes del cielo y qué edificios vecinos ve cada trozo de pared (`Hipatia View`). Con ese mapa visual, calcula cuánta energía solar llega y rebota en cada hora del año (`Hipatia Rad`).
2. **Vía 2 (`Thermal`):** Calcula de forma independiente el equilibrio de calor de los muros y suelos a lo largo de **8.761 estados horarios** (el estado inicial `0` más las `8.760` horas del año), teniendo en cuenta el aire exterior, el interior de los edificios, la radiación infrarroja entre fachadas y el calor acumulado dentro del espesor de las paredes.

Además, el simulador debe funcionar **sin recompilar** cuando el barrio crece desde pequeño hasta gigante:

| Tamaño de barrio | Paneles urbanos ($N$) | Gajos de cielo ($P$) | Cruces `View` ($N \times P$) | Muros térmicos ($N_{\text{th}}$) | Horas ($T$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`base`** *(defecto)* | 1.416 | 2.282 | 3,23 millones | 61 | 8.760 |
| **`medium`** | 2.832 | 4.652 | 13,17 millones | 305 | 8.760 |
| **`large`** | 5.664 | 9.362 | 53,03 millones | 1.220 | 8.760 |
| **`xlarge`** | 11.328 | 21.242 | 240,63 millones | 3.050 | 8.760 |

---

## 2. Bloque 0 — Reglas del juego, hardware real y las 4 garantías de que todo está bien

### 2.1 Frontera legal: ¿qué se puede tocar y qué está prohibido?
El corrector oficial mide únicamente lo que ocurre dentro de la función `execute_models(inputs)` (`practice/student/execution.py`). Por contrato:
- **Zona modificable:** `practice/student/` y nuestras carpetas nuevas (`cpp/`, `benchmarks/`, `docs/`, `.agents/`).
- **Zona intocable:** `modules/` (referencia Python oficial), `practice/infrastructure/`, `practice/run_practice.py` y `data/` (los ficheros de datos superan `600 MB`, por lo que están excluidos de Git). Está terminantemente prohibido leer ficheros de respuestas esperadas (`data/references/` o `expected/`) ni grabar números fijos de tamaño (`1416`, `2282`, `61`, `8760`...) en C++.

### 2.2 Los dos entornos de trabajo: `PC-Casa` vs `Clúster del Laboratorio`

| Máquina | Procesador real | Núcleos físicos / Hilos lógicos | Memoria RAM | Tarjeta gráfica | Uso en el proyecto |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`PC-Lab` (4 PCs idénticos en red bajo WSL2)** | Intel Core i5-14400F (`6P` con HT + `4E` sin HT) | **`10` físicos / `16` lógicos** por PC (**`40` / `64` en total**) | `15,54 GiB` | **4× NVIDIA RTX 3050** (8 GB) | **Mediciones oficiales** (incluye `xlarge`, MPI multinodo y GPU). |
| **`PC-Casa` (desarrollo bajo WSL2)** | AMD Ryzen 5 3600 (homogéneo con SMT) | **`6` físicos / `12` lógicos** | `7,72 GiB` | NVIDIA RTX 2060 | Programación, depuración y pruebas funcionales (`base..large`, y `Thermal xlarge`). |

### 2.3 ¿Cómo sabemos que nuestro C++ calcula exactamente la misma física sin leer cada línea de C?
No hace falta ser experto en C para estar seguro de que el modelo matemático es correcto. El proyecto se apoya en **4 redes de seguridad automáticas e independientes**:

1. **Los `19/19 checks` del corrector oficial (`practice/run_practice.py`):**
   - `3` pruebas en `View` (visibilidad, transmisividades y factores de vista).
   - `6` pruebas en `Rad` (radiación directa, difusa, reflejada, global, métricas de sombra y balance energético anual del barrio).
   - `10` pruebas en `Thermal` (temperaturas, flujos de calor, radiosidad, convergencia exacta y número de iteraciones en cada hora).
2. **El panel automático [`check_control.sh`](../../check_control.sh) (8 controles):** Vigila en un solo comando que no se tocó ningún fichero del profesor, que no hay trampas ni tamaños literales, que compila sin un solo aviso (`-Wall -Wextra -Werror`), que la memoria está limpia, que OpenMP (B2) y MPI (B3) funcionan de verdad, que se pasan los `19/19` y que el repositorio Git no contiene ficheros pesados.
3. **Paridad bit-a-bit (`0,0` de diferencia):** Comparamos la salida secuencial de `1` hilo con la de varios hilos OpenMP (`1T vs 16T` y `16T_A == 16T_B`) y con la de varios procesos MPI (`1` proceso vs `3` rangos MPI). Si dos ejecuciones paralelas dieran distinto, habría una carrera de datos o un fallo de reparto.
4. **Detectores automáticos de memoria (`ASAN`, `UBSAN`, `LSAN`):** Tres programas de prueba (`test_view_sanitize`, `test_rad_sanitize`, `test_thermal_sanitize`) vigilan accesos fuera de límites, punteros colgantes y fugas de memoria.

---

## 3. Bloque 1 — Pasar de Python a C++17 en 1 solo hilo (sin paralelismo aún)

Antes de poner a muchos trabajadores a la vez, el Bloque 1 hace que **1 solo trabajador** (1 hilo de C++17) sea ultrarrápido y no dé pasos en balde. Python es cómodo para investigar, pero al repetir millones de operaciones actúa como un director que tiene que traducir cada orden frase a frase y rellenar formularios nuevos constantemente.

### 3.1 Las cuatro ideas clave del Bloque 1
- **Estantería continua (Memoria plana 1D):** Todos los números se guardan seguidos en una sola fila continua (`row-major`), para que el procesador lea de corrido aprovechando su caché.
- **Agenda sin páginas en blanco (Formato compacto `CSR`):** Un muro solo ve a unas pocas fachadas cercanas; en lugar de guardar tablas gigantes llenas de ceros, guardamos únicamente los vecinos reales.
- **Cuaderno compartido sin fotocopias (`ctypes` *zero-copy*):** Python carga los datos y entrega los resultados al corrector, pero C++ escribe directamente en las mismas páginas de memoria sin fotocopiar cientos de megabytes.
- **Un único motor para cualquier tamaño:** La misma librería `libhipatia_cpp.so` sirve para `base`, `medium`, `large` y `xlarge`.

### 3.2 Qué cambió en cada módulo
- **`Hipatia View` (¿quién ve a quién?):** En `base`, de `2.005.056` parejas de celdas, 7 filtros geométricos rápidos descartan más del `97 %` y dejan solo `42.937` parejas para lanzar rayos 3D. En C++17 se ordenan por casilleros en una sola pasada y se calculan factores de vista y pesos de cielo de un tirón. **Exactitud:** `0` discrepancias en `3.231.312` relaciones de visibilidad.
- **`Hipatia Rad` (luz solar y rebotes):**
  - **Factorización `LU` una sola vez al año:** Como los edificios no se mueven, la matriz de cómo rebota la luz entre fachadas es fija de enero a diciembre. Se prepara su «llave maestra» (`LU`) **una sola vez** (`0,0364 s` en `base`) y se aplica a todo el año.
  - **Saltarse las noches:** De las `8.760` horas del año, durante **`4.631` horas es de noche** o el sol está demasiado bajo. C++17 procesa únicamente las **`4.129` horas diurnas activas**.
  - **Exactitud:** Diferencia anual `< 0,005 MWh` sobre ~`38.008 MWh` (diez veces mejor que la tolerancia oficial de `0,05 MWh`).
- **`Hipatia Thermal` (calor y «memoria térmica» de los muros):**
  - Un muro grueso sigue caliente por la noche por el sol de la tarde. Por esa **memoria histórica de hasta 100 horas** (19 términos activos), **es imposible calcular las 16:00 sin terminar antes las 15:00**. Hay que avanzar paso a paso por las `8.761` horas (`~29.190` iteraciones anuales).
  - Como cada error pequeño se arrastraría mes tras mes, el corrector exige una precisión de **una cienmillonésima (`1e-8`)**. Por eso usamos obligatoriamente **`double` de 64 bits (FP64)** y respetamos el orden exacto de sumas y restas: logramos errores de ~`5e-12` (**dos mil veces mejor** que lo exigido) y **`0` diferencias** en el número de iteraciones.
  - Para acelerar, separamos los patios independientes (búsqueda `BFS`) e invertimos su red infrarroja una sola vez (`0,16 ms` en `base`), leemos la historia térmica en una sola pasada y reutilizamos siempre los mismos vectores en memoria.

### 3.3 Tabla real de resultados del Bloque 1 (1 solo hilo CPU)

| Módulo y Escala | Máquina | Python Original | C++17 Total (`1T`) | C++ Puro (`T_PROC`) | Puente (`T_pack`) | Mejora Total ($G_{\text{lang}}$) | Validación |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`View`** (`base`: 1.416 × 2.282) | PC-Casa | `2,0906 s` | **`0,1895 s`** | `0,1418 s` | `0,0507 s` | **`11,04×`** (`14,74×` puro) | **19/19 OK** |
| **`View`** (`medium`: 2.832 × 4.652) | PC-Casa | `6,7375 s` | **`0,6976 s`** | `0,5327 s` | `0,1565 s` | **`9,66×`** (`12,65×` puro) | **19/19 OK** |
| **`Rad` Isótropo** (`base`: 1.416 × 8.760 h) | PC-Lab | `1,5837 s` | **`0,8793 s`** | `0,8725 s` | `0,0056 s` | **`1,80×`** (`1,82×` puro) | **19/19 OK** |
| **`Rad` Perez Anisótropo** (`base`) | PC-Lab | `4,1011 s` | **`1,4076 s`** | `1,4013 s` | `0,0059 s` | **`2,91×`** (`2,93×` puro) | **19/19 OK** |
| **`Rad` Perez Anisótropo** (`medium`) | PC-Lab | `14,1049 s` | **`4,8463 s`** | `4,8327 s` | `0,0116 s` | **`2,91×`** (`2,92×` puro) | **19/19 OK** |
| **`Thermal` Isótropo** (`base`: 61 muros) | PC-Casa | `2,3627 s` | **`0,1074 s`** | `0,1055 s` | `0,0002 s` | **`22,00×`** (`22,39×` puro) | **19/19 OK** |
| **`Thermal` Anisótropo** (`base`: 61 muros) | PC-Casa | `2,3631 s` | **`0,0969 s`** | `0,0956 s` | `0,0002 s` | **`24,39×`** (`24,71×` puro) | **19/19 OK** |
| **`Thermal`** (`medium`: 305 muros, `iso`/`aniso`) | PC-Casa | `3,30–3,34 s` | **`0,50–0,54 s`** | `0,49–0,54 s` | `0,0002 s` | **`6,06–6,67×`** | **19/19 OK** |
| **`Thermal`** (`large`: 1.220 muros, `iso`/`aniso`) | PC-Casa | `6,52–6,55 s` | **`2,11–2,19 s`** | `2,09–2,17 s` | `0,0003–0,0006 s` | **`2,97–3,11×`** | **19/19 OK** |
| **`Thermal`** (`xlarge`: 3.050 muros, `iso`/`aniso`) | PC-Casa | `12,84–13,59 s` | **`5,71–6,11 s`** | `5,64–5,71 s` | `0,0020–0,0027 s` | **`2,22–2,25×`** | **10/10 Thermal OK** |

*(Estado del Bloque 1: **100 % completado, validado y certificado**).*

---

## 4. Bloque 2 — OpenMP en CPU: todos los núcleos de un mismo ordenador trabajando en equipo

Con un solo hilo ya afinado, el Bloque 2 reparte el trabajo entre **todos los núcleos de una misma máquina** usando memoria compartida (`OpenMP`). Todos los resultados oficiales siguientes se midieron en **`PC-Lab` (`Intel Core i5-14400F`, `15,54 GiB` RAM)** pasando **`check_control.sh --full` (`7 OK | 0 FALLOS`, `19/19 [OK]` hasta `xlarge`)**.

### 4.1 La trampa del procesador híbrido (`6P + 4E`) bajo WSL2
El procesador del laboratorio tiene **`6` núcleos rápidos (P-cores)** con *Hyper-Threading* (`12` hilos) y **`4` núcleos eficientes (E-cores)** sin *Hyper-Threading* (`4` hilos): en realidad son **`10` núcleos físicos y `16` hilos lógicos**. Sin embargo, el virtualizador Hyper-V de Windows/WSL2 esconde esa diferencia y hace creer al sistema que hay **`8` núcleos × `2` hilos**. Si usáramos esa cifra falsa, desperdiciaríamos 2 núcleos físicos. Por eso creamos `detect_physical_cores()` en [`omp_utils.h`](../../cpp/src/common/omp_utils.h), que lee `sysfs` en máquinas normales y reconstruye los **`10` núcleos físicos reales** en el `i5-14400F` bajo WSL2.

### 4.2 Qué descubrimos en cada módulo (números oficiales `PC-Lab`)
- **`Hipatia View` — Reparto dinámico contra la desigualdad:**
  - En el barrio hay mucha desigualdad (coeficiente de **Gini `0,5041`** en `base` y **`0,5024`** en `medium`): el `17,9 %` de los paneles no tiene ningún edificio delante (`0` candidatos), la mediana es `32` (`base`) / `62` (`medium`) y el `1 %` más complejo llega a `138` / `273` (máximo `319`).
  - Con reparto fijo (`static`), los núcleos que acaban pronto esperan ociosos a los que tienen calles estrechas o cayeron en E-cores: en `medium 16T` se queda en **`5,14×`**. Con **`schedule(dynamic, 16)`**, los P-cores rápidos cogen más lotes y **`ray_tracing` salta a `9,58×`** (`9,62×` en `xlarge`).
  - **Cuello de botella real descubierto (`T_pack`):** En `View xlarge 16T`, el cálculo puro C++ acelera **`4,79×`** (`4,4642 s` $\rightarrow$ `0,9311 s`), pero construir las listas Python que exige el corrector (`1,0398 s`, **`52,8 %`** del tiempo total) frena la mejora total a **`2,89×`**.
- **`Hipatia Rad` — Evitar la «pelea de hilos» y el techo de memoria RAM:**
  - Si dejamos que la librería matemática `OpenBLAS` abra sus propios hilos a la vez que `OpenMP`, ambos se estorban (sobresuscripción). Por eso bloqueamos `OPENBLAS_NUM_THREADS=1` (`openblas_set_num_threads(1)`) salvo en la factorización `LU` aislada.
  - Como el puente *zero-copy* con `View` apenas tarda `< 0,3 %`, el speedup total es casi igual al puro. En `xlarge`, **`12T`** logra **`4,25×`** en cielo isótropo (`50,16 s` $\rightarrow$ `11,80 s`) y **`4,06×`** en Perez anisótropo (`81,23 s` $\rightarrow$ `20,01 s`). A partir de ahí, la memoria RAM DDR4 llega a su techo de lectura/escritura y `16T` baja ligeramente (`3,91×` / `3,71×`).
- **`Hipatia Thermal` — La regla de las reuniones (`~29.190` barreras al año):**
  - Como las horas siguen un orden fijo, solo podemos repartir **los muros entre núcleos**, abriendo un único equipo de trabajo anual (`1` barrera por iteración gracias a los patios independientes `BFS`).
  - En **`base` (`61` muros)**, calcular con `1T` cuesta solo `0,0541 s`; reunir a `16` hilos casi `30.000` veces al año hunde el tiempo a **`0,2501 s` (`0,22×`, ¡4,6 veces más lento!)**.
  - Midiendo desde `61` hasta `3.050` muros, el paralelismo empieza a compensar entre **`183` y `244` muros**, así que fijamos el interruptor automático **`kDefaultThermalSpatialThreshold = 256`**.
  - Además, usar los `16` hilos lógicos con E-cores + SMT satura las barreras (`16T` cae a **`1,33–2,09×`** en `xlarge`). Por eso el modo **`AUTO`** usa como tope los **`10` núcleos físicos reales** (`min(muros/64, 10)`), logrando **`1,23–1,45×`** en `medium`, **`2,61–2,65×`** en `large` y **`2,63–2,73×`** en `xlarge` (`1,15–1,19 s`), manteniendo `base` en `1T` sin ninguna pérdida (`0,96–1,00×`).

*(Estado del Bloque 2: **100 % completado, validado `19/19 [OK]` hasta `xlarge` y certificado con gráficas oficiales en `PC-Lab`**).*

---

## 5. Bloque 3 — MPI + OpenMP: repartir el barrio entre varios ordenadores del clúster

Hasta el Bloque 2 solo trabajaba **1 ordenador**. El Bloque 3 une **los 4 PCs del laboratorio en red** (`40` núcleos físicos / `64` hilos lógicos en total).

### 5.1 OpenMP vs MPI en una frase
- **OpenMP** son varios cocineros compartiendo la misma cocina y la misma encimera (rápido, sin enviar paquetes, limitado a 1 PC).
- **MPI** son varias cocinas independientes conectadas por un pasillo: cada PC trabaja en paralelo con su propia memoria y, cuando hace falta, se pasan resultados por red. Por eso separamos siempre el **tiempo de cálculo puro (`T_PROC`)** del **tiempo de comunicación por red (`T_COM`)**.

```mermaid
flowchart LR
    subgraph P["Estrategia 1: pipelined (defecto)"]
        direction LR
        P1["Todos los PCs (0..P-1):\nView -> Rad en equipo"] --> P2["PC 0: desempaqueta Python\n|| PC P-1: calcula Thermal"]
    end
    subgraph D["Estrategia 2: dag_split"]
        direction LR
        D1["PCs 0..P-2:\nView -> Rad en equipo"]
        D2["PC P-1:\nThermal desde el segundo 0"]
    end
```

### 5.2 Cómo hemos repartido los tres módulos sin copiar gigabytes inútiles
- **`View` repartido por filas + `MpiViewRadCache`:** Cada PC calcula su trozo de paneles `[c_start, c_end)`. Los datos pesados que necesita `Rad` (como `transmissivity_local` y `view_factors`) se quedan guardados directamente en **caché C++ interna (`MpiViewRadCache`)**, evitando volverlos a copiar desde Python.
- **`Rad` repartido por columnas horarias (`MPI_Alltoallv`):** Como resolver el sistema de rebotes requiere todas las filas de cada columna horaria, los PCs intercambian únicamente las horas diurnas activas con dos comunicaciones colectivas `MPI_Alltoallv`, resuelven su cupo con `LAPACKE_dgetrs` + `cblas_dgemm` y devuelven el resultado al PC `0`.
- **¿Por qué `Thermal` NO se parte por red?** En `xlarge` (`3.050` muros) todo el año térmico tarda ~`1,15 s` y exige **`~29.190` sincronizaciones**. Mandar un mensaje por red entre PCs en cada iteración multiplicaría la latencia y sería mucho más lento. En lugar de partirlo, **`Thermal` entero corre con OpenMP dentro del último PC (`P - 1`)** solapándose con la otra rama:
  - En **`pipelined`** (por defecto): todos los PCs cooperan en `View -> Rad`, y después el PC `P - 1` calcula `Thermal` al mismo tiempo que el PC `0` desempaqueta `View -> Rad` hacia Python.
  - En **`dag_split`**: el PC `P - 1` empieza `Thermal` **desde el segundo `0`** mientras los PCs `0..P-2` resuelven `View -> Rad`.

### 5.3 Dos trampas reales resueltas y qué está verificado hoy
1. **Afinidad OpenMPI 5 + `libgomp`:** Por defecto, OpenMPI 5 encarcela a cada proceso MPI en **1 solo núcleo físico**, y `libgomp` memoriza ese encierro en el instante en que se carga la librería. Lo solucionamos en `_configure_mpi_process_affinity()` ampliando la máscara de núcleos disjuntos **antes** de cargar `libhipatia_cpp.so` (`RTLD_GLOBAL`) y protegiendo la compilación automática con un candado `flock`.
2. **Parada segura sin bloqueos (`MPI_Abort`):** Si un proceso falla, avisa inmediatamente a todo el clúster con `hipatia_mpi_abort(1)` para no dejar procesos colgados esperando un mensaje que nunca llegará.
3. **Verificación actual vs pendiente de laboratorio:**
   - **Ya verificado en `PC-Casa` (`base`):** Ambos modos (`pipelined` y `dag_split`) pasan **`19/19 [OK]`** tanto en cielo isótropo como anisótropo, con **paridad bit-a-bit `0,0`** entre `1` proceso y `3` rangos MPI en `View`, `Rad` y `Thermal` (`iter_diff = 0`, `conv_diff = 0`) y **0 fugas de memoria** (`ASAN/UBSAN/LSAN`).
   - **Pendiente en `PC-Lab`:** Ejecutar **1 solo comando** ([`benchmarks/measure_mpi_b3.py`](../../benchmarks/measure_mpi_b3.py) con `--hostfile`) sobre los **4 PCs reales en red** para obtener las tablas y gráficas oficiales de escalado multinodo (`S_nodes`, `E_nodes` y `% T_COM` de `base` a `xlarge`).

---

## 6. Bloque 4 — GPU NVIDIA RTX 3050: ¿cuándo compensa la tarjeta gráfica?

*(Estado actual: **diseño técnico preparado, pendiente de implementar y medir en los PCs del laboratorio con `RTX 3050`**).*

Piensa en la **CPU** como un equipo de **10 ingenieros muy listos**, ideales para tareas con muchos «si pasa esto, haz lo otro» y decisiones encadenadas. En cambio, una **GPU** es un ejército de **miles de ayudantes sencillos** que hacen todos la misma cuenta a la vez a una velocidad descomunal.

Dos reglas de oro que se demostrarán en el laboratorio:
1. **Separar siempre el viaje (`T_PCIe`) del trabajo (`T_Kernel`):** Antes de calcular en la GPU hay que enviar los datos por el cable PCIe (`T_COM / T_PCIe`) y luego traer el resultado de vuelta. Si el problema es pequeño, el viaje tarda más que el cálculo. El cronómetro siempre se sincronizará explícitamente (`cudaDeviceSynchronize()`).
2. **La gran asimetría de la `RTX 3050` (`FP32` vs `FP64`):** En precisión simple (`float`, **FP32**), la RTX 3050 rinde en torno a **`~9 TFLOPS`** (enorme para tareas masivas de geometría y luz solar donde el margen de error es más holgado). En precisión doble (`double`, **FP64**), está **recortada `1:64`**, es decir, es **64 veces más lenta**.
   - Por eso **`View` y `Rad`** son buenos candidatos para aceleración GPU (miles de cruces independientes y posibilidad de evaluar FP32 comprobando que el balance anual no se degrade).
   - En cambio, **`Thermal`** combina `8.761` pasos secuenciales con `double` FP64 obligatorio (`atol = 1e-8`), lo que penaliza severamente a una GPU doméstica frente a la CPU.

---

## 7. Bloque 5 — Metodología experimental (Tema 4) e ingeniería Humano–IA

### 7.1 Cómo se mide con rigor científico
- **Calentamiento y repeticiones:** Cada prueba descarta `1` ejecución inicial (*warm-up*) para evitar ruido de caché o carga en frío, y repite **`N ≥ 5` veces** guardando datos crudos en CSV y dibujando **diagramas de caja (*boxplots*)**.
- **Nunca mezclar mejoras distintas:** Separamos estrictamente la mejora de lenguaje en 1 hilo ($G_{\text{lang}} = T_{\text{Python}} / T_{\text{C++}(1)}$ en la **misma CPU**), del *speedup* paralelo real ($S_N = T_{\text{C++}(1)} / T_{\text{C++}(N)}$), eficiencia ($E_N = S_N / N$) y fracción paralelizable de Amdahl ($P$).
- **Dos lentes complementarias (Amdahl × Gustafson):** **Amdahl** fija el tamaño del barrio y añade hilos/PCs (revela cuellos secuenciales como `T_pack` en `View`, DRAM en `Rad` y barreras en `Thermal`); **Gustafson** agranda el barrio (`base` $\rightarrow$ `xlarge`) al tiempo que añade recursos (muestra si la eficiencia real se mantiene alta en problemas grandes).

### 7.2 Cómo trabajamos con agentes de IA (y errores reales que cazamos)
Se diseñó un equipo de **8 roles especializados** (Orquestador, Analista, Perfilador, Desarrollador C++/HPC, Verificador independiente, Experimentador, Documentador paso a paso y Guardián Git), usando **exclusivamente modelos Google Gemini de última generación (`Orchestrator Carbon / Neon` y familia `Gemini 4`)** y manteniendo siempre el verificador separado del desarrollador.

El valor real de la ingeniería se nota en los **fallos reales detectados y corregidos** (documentados en detalle en [`Bitacora_incidencias_ia_defensa.md`](Bitacora_incidencias_ia_defensa.md)):
1. **Topología real del clúster (`B2`):** La IA había supuesto un clúster Linux nativo de `14` núcleos (`6P+8E`); el usuario lo detectó y los logs `/proc/cpuinfo` confirmaron **4 PCs idénticos con WSL2 e `i5-14400F` (`10C/16T` cada uno)**.
2. **Contención SMT y E-cores en `Thermal` (`B2`):** Usar `16` hilos lógicos empeoraba `Thermal` hasta `1,33×`; al limitar `AUTO` a los `10` núcleos físicos reales se recuperó **`2,63–2,73×`**.
3. **Encierro de núcleos en OpenMPI 5 (`B3`):** `--bind-to core` dejaba a cada proceso MPI en `1` núcleo antes de que `libgomp` lo leyera; se resolvió repartiendo afinidad antes de `dlopen`.
4. **Bloqueo de 58 minutos por `defer_unpack` y `atexit` (`B3`):** El rango `1` recibía `None` en lugar de `(None, None)`, lanzaba un error Python y cerraba MPI por su cuenta mientras el rango `0` esperaba. Se corrigió el contrato en todos los rangos y se añadió `MPI_Abort` automático en cualquier excepción.
5. **Acceso a memoria ya liberada (*use-after-free*) en `Rad` MPI (`B3`):** Al liberar temprano `view_factors` de la caché C++ para ahorrar RAM, la fase final (`epilogue`) leía dos columnas ya liberadas y provocaba un *segfault*. Se salvó `f_sink_local`/`f_sky_local` antes de liberar y se re-certificó **`0,0` de paridad**.

---

## 8. Guion rápido de defensa oral — Las 6 preguntas típicas del tribunal

1. **¿Por qué no paralelizaron las 8.760 horas de `Thermal` y cuándo activan OpenMP?**
   > Cada hora de `Thermal` depende de las `100` horas previas (convolución térmica CTF) y del estado anterior en el predictor de punto fijo, por lo que el eje temporal es estrictamente secuencial. Solo paralelizamos los muros en el eje espacial, y únicamente cuando hay al menos **`256` muros**: en `base` (`61` muros), las `~29.190` barreras anuales hacían que `16T` fuera `4,6×` más lento (`0,22×`), mientras que en `xlarge` (`3.050` muros) con `AUTO` (`10` núcleos físicos) aceleramos **`2,63–2,73×`**.
2. **¿Cómo abordan FP32 frente a FP64 en la GPU `RTX 3050`?**
   > La `RTX 3050` es muy rápida en FP32 (`~9 TFLOPS`), pero está recortada **`1:64` en FP64**. Por eso en `View`/`Rad` (con tolerancias más amplias) podemos evaluar FP32 comprobando que el balance energético no se desvíe, mientras que `Thermal` exige `double` FP64 estricto (`atol = 1e-8`) y resulta mucho más eficiente en CPU. *(Implementación y tiempos GPU pendientes en Bloque 4).*
3. **¿Por qué eligieron `schedule(dynamic, 16)` en `Hipatia View`?**
   > Porque la carga geométrica es muy desigual (Gini `0,504` / `0,502`, casi un `18 %` de celdas con `0` obstáculos frente a picos de `319` candidatos) y además el `i5-14400F` mezcla P-cores rápidos y E-cores lentos. En `medium 16T`, `static` se queda en `5,14×`, mientras `dynamic,16` sube `ray_tracing` a **`9,58×`** evitando esperas de cola.
4. **¿Qué optimización clave hicieron en la radiosidad de `Hipatia Rad`?**
   > Como los edificios no cambian de sitio en todo el año, la matriz del sistema lineal de rebotes es constante: la factorizamos (`LU`) **una única vez** al inicio (`O(N³)`), saltamos las `4.631` horas nocturnas sin sol y resolvemos únicamente las `4.129` horas activas con OpenBLAS en modo `1T` bajo OpenMP. En `xlarge` logramos **`4,25×` (`iso`)** y **`4,06×` (`aniso`)** a `12T`.
5. **¿Cómo combinan Amdahl y Gustafson, y cómo evitan engañar con la ganancia de Python a C++?**
   > Medimos siempre `G_lang` (`T_Python / T_C++(1T)` en la **misma CPU**) separado del *speedup* paralelo (`T_C++(1T) / T_C++(NT)` o `T_1R_OMP / T_Rnodes`), y desglosamos `T_pack`, `T_PROC` y `T_COM`. A tamaño fijo (Amdahl) aparecen los techos (`T_pack` `52,8 %` en `View xlarge`, ancho de banda DDR4 en `Rad` y barreras en `Thermal`); al crecer el problema (Gustafson) el cómputo crece más rápido que las sobrecargas fijas.
6. **¿Cómo garantizan que su versión C++/OpenMP/MPI no ha roto la física original?**
   > Con cuatro controles independientes: **`19/19 checks` oficiales** (`atol = 1e-8` en `Thermal`, `0,05 MWh` en balance `Rad`), **`check_control.sh` (`8` controles)**, **paridad bit-a-bit `0,0`** (`1T vs 16T` y `1` proceso vs `3` rangos MPI) y **0 fugas ni errores de memoria** en `ASAN/UBSAN/LSAN`.
