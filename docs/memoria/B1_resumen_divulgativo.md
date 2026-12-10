# Guía Divulgativa del Bloque 1 — ¿Cómo aceleramos el simulador urbano Hipatia pasando de Python a C++17?

> [!NOTE]
> **¿Para quién es este documento?**
> Esta guía explica de forma **intuitiva, visual y sin jerga innecesaria** qué hace el simulador **Hipatia** y cómo hemos conseguido que calcule un año entero de física urbana entre **2 y 24 veces más rápido** usando **un solo hilo de procesador**, manteniendo una precisión matemática prácticamente idéntica al original. Todos los tiempos y cifras que leerás aquí son **mediciones reales** obtenidas en nuestras máquinas de trabajo.

---

## 1. ¿Qué hace exactamente Hipatia?

Imagina que quieres saber cuánta luz solar recibe cada fachada de un barrio, cuánta sombra proyectan unos edificios sobre otros y a qué temperatura se ponen las paredes (tanto por fuera en la calle como por dentro de las viviendas) **hora a hora durante todo un año** (**8.760 horas**, desde el 1 de enero hasta el 31 de diciembre).

Eso es **Hipatia**: un simulador físico urbano dividido en **tres módulos** que trabajan organizados en **dos vías independientes** (como dos trenes que pueden circular a la vez por raíles separados):

```mermaid
flowchart LR
    subgraph Rama1["Vía 1: Geometría y Luz Solar (Onda Corta)"]
        V["1. Hipatia View\n(¿Quién ve a quién\ny cuánto cielo ve?)"] --> R["2. Hipatia Rad\n(Sol directo, luz del cielo\ny rebotes entre fachadas)"]
    end
    subgraph Rama2["Vía 2: Calor y Temperatura (Onda Larga y Muros)"]
        T["3. Hipatia Thermal\n(Temperaturas y flujos de calor\nhora a hora: 8.761 estados)"]
    end
```

1. **Vía 1 (`View` $\rightarrow$ `Rad`):** Primero estudia la geometría del barrio para saber qué partes del cielo y qué edificios vecinos ve cada trozo de pared (`Hipatia View`). Con ese mapa visual, calcula cuánta energía solar llega y rebota en cada hora del año (`Hipatia Rad`).
2. **Vía 2 (`Thermal`):** Calcula de forma independiente el equilibrio de calor de los muros y suelos a lo largo de **8.761 estados horarios** (el punto de partida inicial `0` más las `8.760` horas del año), teniendo en cuenta el aire exterior, la calefacción/aire interior, el calor infrarrojo que se irradian unos muros a otros y el calor que queda acumulado dentro del grosor de las paredes.

---

## 2. ¿Por qué Python iba lento y cuál es el truco del Bloque 1 (C++17 en 1 solo hilo)?

El simulador original estaba escrito en **Python** (apoyado en librerías como NumPy y SciPy). Python es fantástico para diseñar prototipos científicos legibles, pero cuando hay que repetir millones de comprobaciones geométricas o dar decenas de miles de pasos horarios seguidos, funciona como un **director de obra que tiene que traducir cada orden frase por frase y rellenar formularios nuevos en papel borrador miles de veces por segundo**.

Antes de poner a trabajar a 16 u 80 núcleos de procesador a la vez (algo que haremos en los Bloques 2, 3 y 4), el **Bloque 1** resuelve primero lo más importante: **conseguir que 1 solo trabajador (1 único hilo en C++17) haga la tarea sin ningún movimiento inútil**. Para lograrlo aplicamos cuatro ideas muy sencillas:

- **Estantería continua (Memoria plana 1D `row-major`):** En lugar de guardar los datos de cada pared o triángulo repartidos en cientos de cajitas sueltas por la memoria (obligando al procesador a "saltar" buscándolas), colocamos todos los números **uno detrás de otro en una única fila continua**. Así, el procesador lee de corrido a máxima velocidad aprovechando su memoria ultrarrápida (caché).
- **Agenda sin páginas en blanco (Formato compacto `CSR`):** En un barrio, una pared solo ve a unas pocas paredes cercanas, no a las del otro extremo del distrito. En vez de guardar tablas gigantes rellenas con un `90 %` de ceros inútiles, guardamos **únicamente la lista exacta de vecinos que realmente interactúan** (*Compressed Sparse Row*).
- **Cuaderno compartido sin fotocopias (Puente *zero-copy* con `ctypes`):** Python sigue siendo el encargado de cargar los datos y entregar los resultados al corrector oficial, mientras C++17 hace los cálculos pesados. En lugar de "fotocopiar" cientos de megabytes de Python a C++ y vuelta, Python deja el cuaderno abierto sobre la mesa y **C++ escribe directamente en esas mismas páginas** en apenas `0,2` a `11` milisegundos (en `View` tarda `51 ms` solo porque el corrector oficial exige al final una lista especial con etiquetas de texto Python).
- **Un único motor para cualquier tamaño de barrio:** No hay ningún número fijo grabado en el código C++. La misma librería compilada (`libhipatia_cpp.so`) sirve igual para un barrio pequeño (`base`), mediano (`medium`), grande (`large`) o gigante (`xlarge`) sin volver a compilar.

---

## 3. Hito 1.1 — `Hipatia View`: ¿Quién ve a quién en el barrio?

### ¿Qué problema resuelve?
El barrio del caso `base` divide sus `62` fachadas y suelos en **`1.416` celdas** (pequeños paneles) y divide la bóveda celeste y el suelo en **`2.282` direcciones** (como los gajos de una cúpula). El objetivo es averiguar, para las **`3.231.312` combinaciones** posibles (`1.416 × 2.282`), qué ve cada panel al mirar en cada dirección: ¿ve el cielo abierto (`sky`), el horizonte/suelo (`sink`) o choca contra la pared de otro edificio?

### ¿Cómo lo aceleramos?
Lanzar rayos láser 3D desde todas las celdas contra todos los triángulos del barrio a lo bruto sería lentísimo. Igual que cuando miras por tu ventana descartas al instante los edificios que están a tu espalda, el algoritmo aplica **7 filtros geométricos ultrarrápidos** antes de lanzar un solo rayo:
- En el caso `base`, de **`2.005.056` parejas** posibles de celdas (`1.416 × 1.416`), esos filtros descartan de golpe más del `97 %` (muros adosados ocultos, la propia fachada, paredes que se dan la espalda o edificios demasiado lejanos), dejando solo **`42.937` parejas reales** que comprobar con rayos 3D.
- En C++17 organizamos esas parejas con clasificación directa (como repartir cartas en casilleros numerados en una sola pasada, sin reordenar listas gigantes), eliminamos huecos vacíos en los triángulos y calculamos los factores de vista de cielo y edificios en **una única lectura continua** de memoria.

### Resultado medido (PC-Casa)
- **Tiempo total:** bajó de **`2,09 s`** (`2,0906 s`) en Python a **`0,19 s`** (`0,1895 s`) en C++17 (**`11,04×` más rápido**).
- **Cálculo puro en C++17:** solo **`0,14 s`** (`0,1418 s`, **`14,74×` más rápido** que Python).
- **Exactitud:** de las **`3.231.312` relaciones de visibilidad**, C++17 acertó las **`3.231.312` con `0` discrepancias**.

---

## 4. Hito 1.2 — `Hipatia Rad`: Cómo viaja y rebota la luz del sol

### ¿Qué problema resuelve?
Con el mapa de visibilidad listo, `Hipatia Rad` simula las `8.760` horas del año sumando tres fuentes de luz sobre cada fachada:
1. **Luz directa (`beam`):** el rayo directo del sol cuando no lo tapa ningún edificio.
2. **Luz difusa del cielo (`diffuse`):** la claridad de la bóveda celeste, probada en dos modos: cielo uniforme (**isótropo**) y cielo realista (**anisótropo de Perez**, donde la zona cercana al sol y al horizonte brilla más).
3. **Luz reflejada (`reflected`):** la luz que choca en una fachada clara o en el suelo y **rebota** iluminando las fachadas de enfrente.

### ¿Cómo lo aceleramos?
- **Resolver el mapa de rebotes (`LU`) una sola vez al año:** Como los edificios no se mueven de sitio entre enero y diciembre, la geometría de cómo rebota la luz entre paredes es siempre la misma. En C++17 preparamos la "llave maestra" matemática de esa red de rebotes (**descomposición LU**) **una única vez** al empezar el año (tarda apenas **`0,036 s`** en `base`) y la reutilizamos para resolver todo el año.
- **Saltarse las horas de noche:** De las `8.760` horas de un año, durante **`4.631` horas es de noche** o el sol aún no levanta lo suficiente (cero luz solar). En lugar de multiplicar matrices llenas de ceros nocturnos o parches que miran bajo tierra, C++17 filtra y calcula **únicamente las `4.129` horas diurnas activas**, ahorrando más de la mitad del trabajo pesado.
- **Resumen anual en una sola pasada:** Las sumas mensuales, anuales y el balance de energía de todo el barrio se calculan de una sola vez mientras los datos aún están "calientes" en la caché del procesador.

### Resultado medido (PC-Lab)
- **Modo cielo uniforme (`isotropic`):** pasó de **`1,58 s`** (`1,5837 s`) a **`0,88 s`** (`0,8793 s`) $\rightarrow$ **`1,80×` más rápido**.
- **Modo cielo realista (`anisotropic` de Perez):** pasó de **`4,10 s`** (`4,1011 s`) a **`1,41 s`** (`1,4076 s`) $\rightarrow$ **`2,91×` más rápido** (la etapa difusa de Perez por sí sola se aceleró **`4,84×`**, bajando de `2,53 s` a `0,52 s`).
- **Exactitud energética:** sobre un balance anual del barrio de ~`38.008 MWh`, la diferencia respecto a Python es menor de **`0,005 MWh`** (diez veces mejor que el margen permitido de `0,05 MWh`).

---

## 5. Hito 1.3 — `Hipatia Thermal`: El calor y la "memoria térmica" de las paredes

### ¿Por qué las paredes tienen "memoria térmica" y no podemos desordenar las horas?
Si tocas un muro grueso de ladrillo a las 10 de la noche en verano, sigue caliente por el sol que recibió a las 5 de la tarde. En física de edificios, eso significa que la temperatura de una pared en una hora concreta **depende de las temperaturas y flujos de calor de las horas anteriores** (una ventana histórica de hasta 100 horas, con 19 términos activos).

Por culpa de esa "memoria", **es imposible calcular las 16:00 sin haber terminado antes las 15:00, ni calcular julio antes que junio**: hay que avanzar estrictamente paso a paso a través de los **`8.761` estados horarios**. Además, dentro de cada hora, las fachadas se intercambian calor infrarrojo mutuo hasta alcanzar el equilibrio (unas `3,3` rondas de ajuste por hora: **`29.190` iteraciones al año**).

### ¿Por qué aquí hace falta una precisión decimal extrema (`double` de 64 bits)?
En radiación solar bastaba con acertar a la diezmilésima (`0,0001 W/m²`). En cambio, en `Thermal`, como cada hora se apoya en el resultado de las horas previas y decide cuándo parar de iterar con un margen del `0,05 %`, un redondeo minúsculo podría cambiar el número de iteraciones o ir acumulándose mes tras mes. Por eso el corrector exige errores menores que **una cienmillonésima** (**`0,00000001`**, es decir, `1e-8`). Para lograrlo usamos números decimales de doble precisión (**`double` de 64 bits**) en todos los cálculos y respetamos el mismo orden exacto de sumas y restas: nuestro código C++17 clava las temperaturas y flujos con un error máximo de **`0,000000000005`** (~`5e-12`, **dos mil veces más preciso** de lo exigido) y con **`0` diferencias** en el número de iteraciones en las `8.761` horas.

### ¿Cómo lo aceleramos hasta 24 veces?
1. **Separar patios/bloques independientes e invertir su red infrarroja una sola vez:** En el caso `base` (`61` muros térmicos), de `3.721` cruces posibles solo `294` se ven entre sí. Nuestro C++17 detecta automáticamente los grupos o patios independientes (mediante búsqueda en grafos `BFS`) y calcula la solución inversa de cada grupo **una sola vez antes de empezar el año** en apenas **`0,16 milisegundos`**.
2. **Leer la memoria térmica en un solo barrido:** Donde Python hacía 6 pasadas separadas (`einsum`) cada hora para recordar el calor pasado (`52.566` llamadas al año), C++17 lee el historial **una sola vez por hora**.
3. **Precalcular propiedades fijas del muro y cero papeleo temporal:** Las constantes de conducción de cada pared se preparan antes del bucle anual y se reutilizan siempre los mismos vectores en memoria (`0` reservas ni borrados durante las `8.761` horas).

### Resultado medido (PC-Casa)
- **Caso `base` (`61` celdas térmicas):** bajó de **`2,36 s`** (`2,3627 s` / `2,3631 s`) en Python a solo **`~0,10 s`** (`0,1074 s` isótropo / `0,0969 s` anisótropo) $\rightarrow$ **entre `22,00×` y `24,39×` más rápido** en un solo hilo.
- **Escalado hasta barrios 50 veces mayores (`xlarge`, `3.050` celdas térmicas):** completa todo el año (`29.190` iteraciones sobre `3.050` celdas) en **`5,71–6,11 s`** (`12,84–13,59 s` en Python).

---

## 6. Resumen Comparativo del Bloque 1, ¿qué son los `19/19 checks` y qué sigue ahora?

### Tabla resumen de resultados reales (1 solo hilo CPU)

| Módulo y Escala | Máquina de Medida | Python Original | C++17 Total (`1` hilo) | Cálculo Puro C++ (`T_PROC`) | Puente Python$\leftrightarrow$C++ (`T_pack`) | Mejora Total ($G_{\text{lang}}$) | Validación Oficial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`View`** (`base`: 1.416 celdas × 2.282 parches) | PC-Casa | `2,0906 s` | **`0,1895 s`** | `0,1418 s` | `0,0507 s` | **`11,04×`** (`14,74×` puro) | **19/19 OK** |
| **`View`** (`medium`: 2.832 celdas × 4.652 parches) | PC-Casa | `6,7375 s` | **`0,6976 s`** | `0,5327 s` | `0,1565 s` | **`9,66×`** (`12,65×` puro) | **19/19 OK** |
| **`Rad` Isótropo** (`base`: 1.416 celdas × 8.760 h) | PC-Lab | `1,5837 s` | **`0,8793 s`** | `0,8725 s` | `0,0056 s` | **`1,80×`** (`1,82×` puro) | **19/19 OK** |
| **`Rad` Perez Anisótropo** (`base`: 1.416 × 8.760 h) | PC-Lab | `4,1011 s` | **`1,4076 s`** | `1,4013 s` | `0,0059 s` | **`2,91×`** (`2,93×` puro) | **19/19 OK** |
| **`Rad` Perez Anisótropo** (`medium`: 2.832 × 8.760 h) | PC-Lab | `14,1049 s` | **`4,8463 s`** | `4,8327 s` | `0,0116 s` | **`2,91×`** (`2,92×` puro) | **19/19 OK** |
| **`Thermal` Isótropo** (`base`: 61 muros × 8.761 h) | PC-Casa | `2,3627 s` | **`0,1074 s`** | `0,1055 s` | `0,0002 s` | **`22,00×`** (`22,39×` puro) | **19/19 OK** |
| **`Thermal` Anisótropo** (`base`: 61 muros × 8.761 h) | PC-Casa | `2,3631 s` | **`0,0969 s`** | `0,0956 s` | `0,0002 s` | **`24,39×`** (`24,71×` puro) | **19/19 OK** |
| **`Thermal`** (`medium`: 305 muros × 8.761 h, `iso`/`aniso`) | PC-Casa | `3,30–3,34 s` | **`0,50–0,54 s`** | `0,49–0,54 s` | `0,0002 s` | **`6,06–6,67×`** | **19/19 OK** |
| **`Thermal`** (`large`: 1.220 muros × 8.761 h, `iso`/`aniso`) | PC-Casa | `6,52–6,55 s` | **`2,11–2,19 s`** | `2,09–2,17 s` | `0,0003–0,0006 s` | **`2,97–3,11×`** | **19/19 OK** |
| **`Thermal`** (`xlarge`: 3.050 muros × 8.761 h, `iso`/`aniso`) | PC-Casa | `12,84–13,59 s` | **`5,71–6,11 s`** | `5,64–5,71 s` | `0,0020–0,0027 s` | **`2,22–2,25×`** | **10/10 Thermal OK** |

*(Nota: En PC-Casa bajo WSL2 con `7,7 GiB` de memoria RAM, los tres módulos juntos superan el examen completo `19/19 OK` en `base`, `medium` y `large`, y `Thermal` supera además directamente sus `10/10` pruebas oficiales en el tamaño gigante `xlarge` de `3.050` muros).*

### ¿Qué significa haber superado los `19/19 checks` oficiales (y los detectores `ASAN`)?
El simulador cuenta con un **inspector automático oficial** (`practice/run_practice.py`) que somete los resultados a **19 exámenes independientes**:
- **3 pruebas en `View`** (etiquetas de visibilidad, transmisividades y matriz de factores de vista).
- **6 pruebas en `Rad`** (radiación global y por componentes, métricas de sombreamiento, suma horaria y conservación de la energía anual del distrito).
- **10 pruebas en `Thermal`** (temperaturas interiores y exteriores, flujos de calor conductivos y radiativos, radiosidad infrarroja, convergencia exacta hora a hora y número de iteraciones).

Superar **`19/19 [OK]`** con **`0` valores inválidos (`NaN`/`Inf`)** y **`0` fugas o errores de memoria** (auditado con herramientas detectoras de fallos `AddressSanitizer` y `UndefinedBehaviorSanitizer`) certifica que nuestro motor C++17 es **científicamente idéntico al modelo físico original**, sin trucos ni atajos que sacrifiquen precisión.

### ¿Qué viene ahora en el Bloque 2? (Trabajar en equipo con varios núcleos de CPU — OpenMP)
Hasta aquí todo el trabajo lo ha hecho **un único hilo de CPU**. Ahora que ese trabajador individual es rapidísimo y tiene los datos ordenados en memoria plana, en el **Bloque 2** pondremos a **todos los núcleos del procesador a trabajar en equipo mediante OpenMP**:
- En **`Hipatia View`**, repartiremos las celdas del barrio entre varios núcleos de forma **dinámica** (para que los núcleos rápidos o con fachadas despejadas ayuden inmediatamente a los que tienen calles estrechas llenas de obstáculos).
- En **`Hipatia Rad`**, varios núcleos calcularán en paralelo las horas diurnas del modelo de Perez y la resolución matricial de rebotes.
- En **`Hipatia Thermal`**, como las horas no se pueden desordenar, aplicaremos **trabajo en equipo inteligente según el tamaño del barrio**: en el barrio pequeño (`base`, que ya tarda solo `0,10 s`), reunir a muchos núcleos `29.190` veces al año haría perder más tiempo "en reuniones de coordinación" que calculando; en cambio, cuando el barrio crece a cientos o miles de paredes (`medium`, `large` y `xlarge`, de `0,50 s` a `6,11 s`), repartir las paredes entre varios núcleos permitirá recortar drásticamente el tiempo total.
