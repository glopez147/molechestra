# Glosario de la traducción al inglés (2026-11-22)

El código de `molechestra/` y `tests/` pasa a inglés: nombres de módulo, de función
y de variable, docstrings, comentarios y **los mensajes que ve el usuario**.
Las bitácoras (`PROJECT.md`, `ANALISIS.md`, `STATUS.md`, `contexto_molechestra_ES.md`,
`CLAUDE.md`) y los manuales `*_ES.md` **quedan en castellano**.

Este archivo existe para que todo el código diga lo mismo de la misma manera.

## Términos

| castellano | inglés | nota |
|---|---|---|
| etapa | stage | `molechestra <stage>`, nunca "step" |
| corrida | run | |
| ligando | ligand | |
| cofactor | cofactor | |
| proteína | protein | |
| receptor | receptor | |
| pose | pose | |
| caja | box | la de docking y la de solvatación |
| semilla | seed | |
| carga (formal, parcial) | charge | `formal charge`, `partial charge` |
| cargas | charges | |
| campo de fuerza | force field | |
| parámetros | parameters | |
| biblioteca (de parámetros) | library | |
| huella (del entorno) | fingerprint | |
| residuo | residue | |
| cadena | chain | |
| hueco de cadena | chain gap | |
| enlace | bond | |
| enlace peptídico | peptide bond | |
| agua / aguas | water / waters | |
| sal de fondo | background salt | |
| disolvente, solvente | solvent | |
| solvatar | solvate | |
| tapa (ACE/NME) | cap | |
| sitio metálico | metal site | |
| primera esfera | first shell | |
| topología | topology | |
| trayectoria | trajectory | |
| réplica | replica | |
| calentamiento | heating | |
| equilibrado | equilibration | |
| producción | production | |
| restraint | restraint | se deja en inglés, ya era así |
| máscara | mask | la de Amber |
| archivo | file | |
| carpeta | folder | |
| ruta | path | |
| nivel de teoría | level of theory | |
| geometría | geometry | |
| confórmero | conformer | |
| encimado / solapado | overlapping | "the pose overlaps the receptor" |
| estirado (enlace) | stretched | |
| avisar | warn | |
| abortar | abort | |
| saltear | skip | |

## Mensajes

* El prefijo de etapa **no se traduce ni se mueve**: `[param] ...`,
  `[tleap] ...`, `recprep: ...`. Es lo que la gente busca en el log.
* Inglés británico, como el MANUAL ya traducido: `parameterise`,
  `neutralise`, `optimisation`, `behaviour`.
* Los mensajes de error siguen el patrón de siempre: **qué pasó, por qué
  importa y qué hacer**. Si el mensaje en castellano daba una instrucción
  (`Usa --refresh-params`), el inglés la da igual (`Use --refresh-params`).
* Nada de tildes ni eñes en el código (ya era la convención): el inglés lo
  resuelve solo.
* Los nombres de flags, archivos, claves de `state.json` y resnames **no se
  tocan** en esta pasada: son interfaz.

## Qué NO se traduce

* Las citas bibliográficas y los nombres propios.
* Los nombres de archivo que el pipeline produce (eso va en su propia fase,
  con lectura compatible de los nombres viejos).
* Las claves de `state.json`, `validation.json`, `summary.json` y demás
  archivos que ya están en disco de corridas hechas.
* Los `F-NN` y las referencias a `PROJECT.md §x` o `ANALISIS.md`.
