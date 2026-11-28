# Optimizador

## Grafo del repo (graphify) — consultar primero

Antes de buscar información o contexto, ir al grafo en `graphify-out/`. No hacer grep ni Read amplios sin pasar antes por él.

1. **Orientación:** leer `graphify-out/GRAPH_REPORT.md` (god nodes, comunidades, conexiones). Sirve como guía de dónde mirar.
2. **Preguntas concretas:** `graphify query "<pregunta>"`. Para rutas entre conceptos, `graphify path "A" "B"`; para un nodo, `graphify explain "X"`.
3. **Fuente o guía según el caso:**
   - Si el grafo responde la pregunta (estructura, quién llama a qué, relaciones entre módulos), usarlo como fuente y citar `source_location`.
   - Si no basta (valores, lógica interna, detalle numérico), usarlo como guía: sacar de él los ficheros y líneas relevantes y leer solo eso.
4. **Actualizar** tras cambios de código: `graphify update .` (solo AST, sin LLM). Para docs, papers o imágenes: `/graphify --update`.

El grafo es solo estructura del código. El estado y las decisiones del proyecto están en `RESUMEN.md`, que se lee al inicio de cada sesión.

## Antes de simular

Leer `docs/PROTOCOLO_SIMULACION.md` antes de lanzar cualquier simulación o ante dudas de parámetros: y⁺ < 1 siempre (malla según Re), doble GPU, parada por convergencia, checklists.
