# Estudio: cómo añadir un análisis

Estudio (`estudio/`) es la aplicación del simulador: GUI Qt, CLI JSON y servidor MCP sobre **un mismo
núcleo**. Cada análisis es **un fichero** en `estudio/modulos/`. Al soltarlo ahí aparece solo en las tres
caras: página en la GUI (formulario, ayudas, sugeridos, vista en vivo), órdenes de la CLI y herramientas MCP.

```
estudio/
  nucleo/esquema.py     Param, Bloque, Aviso; comprobar/expandir/describir
  nucleo/registro.py    descubre estudio/modulos/*.py (los que tienen ID)
  nucleo/runs.py        runs/estudio/<id>: crear, lanzar, estado, parar, listar
  nucleo/trabajador.py  proceso GPU que corre UN caso (modulo.correr)
  nucleo/eventos.py     Emisor: estado.json, eventos.jsonl, vivo.npz
  nucleo/cola.py        lotes en las 2 GPUs con MPS (4/GPU f32, 6 f64, 3 sin MPS)
  comun.py              geometria, bloques de malla, sugerencias del protocolo, y+, bucle incompresible
  modulos/              mallado, incompresible, incompresible_movil, multielemento, compresible,
                        compresible_movil, optimizacion
  gui/                  tema (tokens de App_Finanzas), formulario, visor (pyqtgraph), paginas/
  cli.py                python -m estudio <orden>   (todo JSON)
  mcp_servidor.py       python -m estudio.mcp_servidor (stdio, sin dependencias)
```

Lanzar: `PYTHONPATH=. .venv/bin/python -m estudio` (GUI) o `... -m estudio --help` (CLI).

## Contrato

```python
"""Mi analisis: una linea de que hace."""
from estudio import comun as K
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ORDEN = "mi_analisis", "Mi análisis", 70     # ORDEN: posicion en la barra lateral
ICONO_NAV = "◇"                                          # opcional
DESCRIPCION = "Una o dos frases: lo que ve el usuario bajo el titulo y lo que lee un agente."

BLOQUES = [
    K.p_geometria(),                    # reutilizable: geometria + topologia (C, O, suelo)
    Bloque("Flujo", (
        Param("re", "Reynolds", "f", 1e5, "Ayuda larga: que hace, valores medidos, cuando tocarlo.",
              rango=(1, 1e10), barrible=True),          # barrible: una lista lanza un lote
        Param("modelo", "Modelo", "c", "a", "…", opciones=(("a", "Opcion A"), ("b", "Opcion B"))),
        Param("x", "Algo de B", "f", 1.0, "…", unidad="c", nivel="avanzado",
              visible_si={"modelo": "b"}),               # solo se ve (y se valida) con modelo == b
    ), "Descripcion corta del bloque."),
    *K.BLOQUES_MALLA,                   # todos los parametros de malla, con sus ayudas
    K.bloque_ejecucion(),               # t_final, parada por fuerzas, muestreo, GPU/CPU, precision
]
PRESETS = {"Ejemplo · Re 1e5": {"re": 1e5}}     # opcional: menu "Ejemplos…"
GRAFICAS = (("t", "Cl"), ("t", "Cd"))           # opcional: pares (x, y) de las metricas emitidas


def sugerir(p):        # opcional: lo que propone el protocolo -> boton ↺ junto a cada campo
    return K.sugerir_malla(p)


def validar(p):        # obligatorio: reglas de ingenieria (error bloquea el lanzamiento)
    return [Aviso("error", "explicacion accionable", "clave")] if p["x"] < 0 else []


def previsualizar(p):  # opcional: (X, Y, info, calidad) para la vista previa; por defecto K.generar_malla
    ...


def correr(p, carpeta, ev):
    """Corre en el trabajador (proceso aparte, GPU). Devuelve el dict de resultados.json."""
    X, Y, info = K.generar_malla(p)
    ...
    for k in range(pasos):
        ...
        ev.metricas(t=t, Cl=cl, Cd=cd)          # historia -> graficas y eventos.jsonl
        ev.progreso(k / pasos, "texto corto")   # barra de progreso
        ev.campo(X, Y, {"vel": u, "p": p})      # vista en vivo (submuestreada, 1/s como mucho)
        if ev.parada_pedida():                  # boton Parar / CLI parar / MCP parar
            break
    return {"Cl": cl, "Cd": cd, "y_mas_max": ymax}
```

Reglas:

- `p` llega ya validado y convertido (tipos, rangos, opciones). Un parametro opcional vacio llega como `None`.
- Listas de cosas que el usuario arma (elementos, tramos…): `Param(clave, etiqueta, "tabla", [filas],
  columnas=(Param(...), ...))`. La GUI da una lista con *Añadir / Duplicar / Quitar / ↑ ↓* y la ficha de la
  fila elegida; el `visible_si` de cada columna mira su fila. Llega como lista de dicts con todas las columnas;
  por CLI/MCP, JSON. Ejemplo: `elementos` en `modulos/multielemento.py`.
- `CLAVES_PREVIA` (opcional): claves que al cambiar rehacen la vista previa.
- Los campos de `ev.campo` van en celdas (`(ny-1, nx-1)`) con `X, Y` en vertices; nombres conocidos por el
  visor: `vel p cp nu_t gamma mach rho vort` (cualquier otro se muestra con su clave).
- `resultados.json` con escalares en la raiz (`Cl`, `Cd`, `L_D`, `y_mas_max`, `t`, `motivo`) se ve en
  Inicio, Resultados y en `cli resultados`. Diccionarios anidados se guardan pero no se tabulan.
- Figuras en `carpeta/figuras/*.png` (matplotlib Agg, al final; nunca dentro del bucle).
- Si el modulo necesita una pagina distinta, puede definir `pagina()` que devuelva un `QWidget`.
- Protocolo (`docs/PROTOCOLO_SIMULACION.md`): y+ max < 1 siempre; `sugerir` debe proponer la malla segun Re
  (`K.sugerir_malla`) y `correr` medir el y+ real y avisar si no cumple.

Documenta el estudio nuevo en `docs/ESTUDIOS.md` con una seccion `## Nombre (`id`)`: la app la muestra
en el panel Ayuda de su pagina ("Ver guia") y en la pagina Guia. La malla va dentro del
estudio: incluye `*K.BLOQUES_MALLA` (o una copia con `K.con_defectos`) y su `sugerir` fija dominio y malla;
un estudio con malla propia expone `previsualizar(p) -> (X, Y, info, calidad)` y `CLAVES_PREVIA`.

## Pruebas

`tests/test_estudio.py` comprueba que todos los modulos del registro cumplen el contrato (esquema bien
formado, defectos validos, `describir` serializable). Un modulo nuevo entra en esas pruebas sin tocarlas.
