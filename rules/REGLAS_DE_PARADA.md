# Idea A: prueba sobre los correctores de errores de NVIDIA. Reglas escritas antes de empezar

Escrito el 14 de noviembre de 2026, antes de ejecutar nada. Estas reglas no se cambian después de ver resultados; si
hubiera que cambiar alguna, se anota aquí con fecha y motivo.

## Qué se pregunta

NVIDIA publicó dos redes neuronales (la «rápida» y la «precisa») que corrigen errores antes de pasar el resultado a un
corrector clásico. La pregunta: ¿existe un conjunto pequeño de fallos (menos de la mitad de la distancia del código, a
las distancias 9 y 13 para las que NVIDIA las ofrece) con el que la red más el corrector clásico se equivocan y el
corrector clásico solo acierta?

## Dónde se calcula

**Nada se calcula en el portátil** (regla del autor, 14-11-2026). Todo corre en una máquina de la nube del proyecto
«P6 Research», que se enciende solo con el sí del autor para cada encendido (máquina, horas y euros dichos antes), se
apaga sola y se borra al terminar la prueba. El programa de NVIDIA se ejecuta una sola vez, en esa máquina, como
referencia.

> **Cambio del 14-11-2026, antes de ejecutar nada.** La lectura del programa de NVIDIA mostró que no arranca sin
> tarjeta gráfica, y el proyecto de Google tiene ese permiso en cero. A propuesta del autor, todo se ejecuta en un
> cuaderno **privado** de su cuenta de Kaggle (gratis, con tarjeta gráfica), con los archivos de pesos en un conjunto
> de datos **privado**. La máquina de Google queda solo como reserva, con el sí del autor para cada encendido. En el
> portátil sigue sin calcularse nada: desde él solo se envía el cuaderno y se recogen los resultados.

## Reglas de parada

1. **Copia exacta.** Mi copia del programa debe dar, con las mismas entradas, exactamente la misma salida que el de
   NVIDIA en al menos 10 000 casos. Una sola diferencia sin explicar: se para.

   > **Primer cambio del 14-11-2026, antes de ejecutar nada (SUSTITUIDO por el segundo, más abajo; se conserva para
   > que conste).** Decía: las decisiones de mi copia deben coincidir con las de NVIDIA fuera de un margen alrededor
   > del umbral, fijado con una cota demostrada del error de redondeo calculada solo a partir de los pesos; se para
   > con una sola diferencia fuera del margen o si los casos dentro del margen pasan de 1 por cada 10 000
   > decisiones; el modelo «preciso» se audita solo a distancia 13.

   > **Segundo cambio del 14-11-2026, antes de ejecutar nada. ES UNA PROPUESTA: vale solo cuando el autor diga que
   > sí, y hasta entonces no se ejecuta nada.** El programa de la sesión se niega a arrancar si no encuentra, al
   > final de este recuadro, la línea «ACEPTADO por el autor» con su fecha.
   >
   > **Por qué hace falta** (lo encontraron los dos lectores que revisaron el plan, sin ejecutar nada):
   > - El primer cambio no se puede cumplir. Un margen calculado solo a partir de los pesos sale, con toda
   >   probabilidad, más grande que las propias salidas de la red: todas las decisiones caerían dentro del margen
   >   y la prueba pararía nada más empezar, sin haber comprobado nada. Además, nadie fuera de NVIDIA sabe cómo
   >   redondea por dentro la tarjeta gráfica, así que no hay cota demostrable para ella.
   > - No estaba dicho qué es una «decisión» ni cómo se cuenta «1 por cada 10 000».
   >
   > **La regla 1 pasa a tener dos partes.** Cada modelo debe pasar las dos con al menos 10 000 casos (el «rápido»
   > a distancia 9; el «preciso» a distancia 13, porque NVIDIA no lo ofrece para distancias menores):
   > - **1a. Copia exacta, sin margen.** El programa de NVIDIA se ejecuta haciendo las cuentas de la red con
   >   números de doble precisión (su red, su lector de pesos, su tratamiento de la salida y su corrector
   >   clásico; solo cambia el tipo de número). Mi copia debe dar exactamente lo mismo en todo: el circuito, las
   >   entradas de la red, cada decisión, las señales que quedan y la respuesta final. Las entradas de la red se
   >   comparan en todos los casos, no en una muestra. Una sola diferencia, o menos de 10 000 casos comprobados:
   >   se para.
   > - **1b. Con la aritmética reducida de verdad.** El programa de NVIDIA se ejecuta tal como se publica, en
   >   tarjeta gráfica y con su aritmética de 16 bits, en sus dos modos de funcionamiento (con y sin el paso de
   >   optimización que trae activado), sobre los mismos casos. Si uno de los dos modos no llega a ejecutarse, la
   >   parte 1b queda «incompleta», no «aprobada».
   > - **El margen de la parte 1b** se fija antes de comparar esos casos, con casos de calibración distintos,
   >   sacados aparte. Es el doble de la mayor diferencia entre la salida de la red de NVIDIA (16 bits) y la de mi
   >   copia (doble precisión), mirando solo las casillas de calibración cuya salida, en mi copia, está a menos
   >   de 1 del umbral. Además, la mayor diferencia en todas las casillas debe ser menor que 0,5; si no, se para:
   >   así ninguna decisión lejos del umbral puede cambiar sin que se vea.
   > - **Cuándo para la parte 1b.** Si una decisión difiere de la de NVIDIA estando su salida, en mi copia, fuera
   >   del margen; o si la respuesta de NVIDIA difiere de la mía en un caso que no tiene ninguna decisión dentro
   >   del margen.
   > - **Qué es un caso y qué es una decisión.** Un caso es una ejecución simulada del circuito. Una decisión es
   >   cada casilla de la salida de la red que cambia el resultado del programa de NVIDIA: 2 097 por caso a
   >   distancia 9 y 6 409 a distancia 13. El programa lee además 81 y 169 casillas por caso que no cambian nada:
   >   se comparan y se informan, pero no cuentan ni paran la prueba.
   > - **Tope.** Las decisiones dentro del margen se cuentan y se informan, por decisión y por caso. Se para si
   >   pasan de 1 por cada 10 000 decisiones, contando juntos todos los casos de un modelo. Si salta solo este
   >   tope, la búsqueda de fallos no se hace, pero sí se terminan las comparaciones de los dos modelos, y el
   >   autor decide con los números delante.
   > - **Tarjeta gráfica.** Solo vale una T4 o más moderna (capacidad de cálculo 7.5 o superior): en las antiguas
   >   el paso de optimización de NVIDIA no funciona. Sin tarjeta gráfica la parte 1b no se puede comprobar: la
   >   sesión lo dice y la regla 1 queda sin pasar.
   > - **La búsqueda de fallos en un modelo solo se ejecuta si ese modelo tiene aprobadas las partes 1a y 1b.**
   >   Si en ese modelo la parte 1b queda «incompleta» o sin evaluar, o si salta el tope, no se busca en él:
   >   primero se resuelve la regla 1. Que el otro modelo quede «incompleto» o sin evaluar (por ejemplo, por
   >   falta de memoria de la tarjeta a distancia 13) no impide buscar en el que sí está aprobado. Si en
   >   cualquiera de los dos aparece una diferencia real (parte 1a, o parte 1b fuera del margen), se para todo.
   >   (Precisión añadida el 16-11-2026, antes de ejecutar nada, a petición de los lectores que revisaron el
   >   programa.)
   > - **Cómo se lee cada frase al programarla** (precisiones del 16-11-2026, antes de ejecutar nada, para que
   >   el sí del autor cubra exactamente lo que hace el programa):
   >   - El ensayo corto a distancia 3 que lista fallos cuenta como búsqueda: también espera a la regla 1.
   >   - El límite de 0,5 se exige en los casos de calibración. En los casos de prueba esa misma cantidad se
   >     informa; lo que para la prueba en ellos es una decisión distinta fuera del margen.
   >   - El margen, el límite y el tope se cuentan sobre decisiones. «Dentro del margen» incluye el caso de
   >     igualdad.
   >   - Hay una comprobación más estricta que el texto: en doble precisión, las salidas de la red de NVIDIA y
   >     las de mi copia deben coincidir con una tolerancia de una millonésima (absoluta y relativa).
   >   - Un modo de NVIDIA «se ha ejecutado» si su propio registro lo declara y, en la ejecución que yo observo,
   >     si el módulo quedó optimizado tras la primera llamada. Desde fuera no se puede comprobar que el programa
   >     de NVIDIA, sin modificar, generó de verdad el código optimizado: eso se dice en el informe.
   >   - Los 10 000 casos por modelo se cuentan juntando las dos bases y las dos tasas de error.
   >   - En la regla 2, una «corrección» es una decisión igual a 1 en una casilla que cambia el resultado. Para
   >     la prueba si sale del programa de NVIDIA (en doble precisión o con su aritmética real) o de mi copia en
   >     doble precisión. En las casillas que no cambian nada se informa y no para.
   >   - Antes de comprobar el sí del autor, el cuaderno solo muestra la máquina y copia el código: no instala
   >     nada ni ejecuta ningún paso.
   >   - Las 9 horas limitan los pasos de la sesión; la recogida de los resultados va después, y el límite total
   >     del cuaderno es de 10 horas.
   > - La regla 2 se comprueba también en el programa de NVIDIA, no solo en mi copia, y para los dos modelos.
   > - Los programas de la prueba no apagan ni borran nada. En Kaggle la ejecución termina sola al acabar el
   >   último paso, y el propio programa no deja que ningún paso siga pasadas 9 horas. En la máquina de reserva
   >   de Google, quien la encienda debe ponerle desde fuera un tope de horas.
   >
   > **Aceptación:** ACEPTADO por el autor el 16-11-2026
2. **Cordura.** Si con cero fallos la red propone alguna corrección, se para y se revisa la copia.
3. **Búsqueda con tope.** Como mucho 500 000 candidatos por modelo. Sin ningún caso demostrado al llegar al tope: se
   para. No se amplía el tope después de mirar.
4. **Qué cuenta como caso demostrado.** El fallo se comprueba sin depender del redondeo de la máquina ni de cómo
   desempata el corrector clásico, y se mantiene con la aritmética reducida con la que NVIDIA despliega la red.
5. **Qué vale un artículo.** Solo si ocurre al menos una de estas tres cosas:
   - hay un caso demostrado en el modelo «preciso»;
   - el fallo pesa a tasas de error realistas (el cruce con el corrector clásico queda por encima de una
     diezmilésima a distancia 9, contando los dos lados de la misma manera);
   - hay un patrón que se repite y hace que la pérdida crezca con el tamaño del código.
6. **Si solo sale el caso débil** (el modelo «rápido» pierde una unidad de distancia y nada más): se publica el
   comprobador con una nota corta, con el crédito a los trabajos que ya lo anticipaban, y se para.
7. **Si otro grupo lo publica antes** (o NVIDIA publica su propia comprobación): se para y se decide de nuevo.

## Dinero

- Tope de la prueba: 35 €. Con Kaggle, la estimación es 0 €; la máquina de Google solo se usaría como reserva.
- Cada encendido de la máquina de Google con el sí del autor. Se informa del gasto con el dato de la consola.

## Fecha de decisión

Sigue o para: 29 de noviembre de 2026.

## Lo que hace el autor

- Aceptar él mismo las condiciones de descarga de NVIDIA y descargar los archivos (carpetas
  `downloads/nvidia_weights/fast/` y `downloads/nvidia_weights/accurate/`). **Hecho el 14-11-2026** (registro en
  `downloads/nvidia_weights/REGISTRO_DE_DESCARGAS.md`).
- Decir sí o no al segundo cambio de la regla 1.
- Dar o negar el sí de cada encendido de la máquina de Google, si llegara a hacer falta.
- Decidir, si hay un caso demostrado, si se avisa a NVIDIA antes de publicar y si se busca un lector experto.
