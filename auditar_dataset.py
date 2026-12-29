import collections, json, re, sys

ruta = sys.argv[1]
vetados = [
    "ia", "ai", "llm", "modelo de lenguaje", "inteligencia artificial",
    "asistente", "chatbot", "bot", "red neuronal", "entrenado por",
    "desarrollado por", "creado por",
    "opero", "operar", "entrada", "entradas", "salida", "salidas",
    "entorno", "recursos", "perfil", "ejecutar", "parámetro", "parametro"
]
dogmas = [
    "por mi arquitectura", "mi arquitectura me impide", "es imposible que",
    "siempre podre", "nunca podre"
]

errores = 0
cierres = collections.Counter()
total = 0

with open(ruta, "r", encoding="utf-8") as f:
    for i, linea in enumerate(f, 1):
        linea = linea.strip()
        if not linea:
            continue
        total += 1
        obj = json.loads(linea)
        ast = next((m["content"] for m in obj["messages"] if m["role"] == "assistant"), "")
        low = ast.lower()
        for t in vetados:
            if re.search(rf"\b{re.escape(t)}\b", low):
                print(f"[ERROR] L{i} vetado '{t}': {ast}")
                errores += 1
        for d in dogmas:
            if d in low:
                print(f"[ALERTA] L{i} dogma '{d}': {ast}")
                errores += 1
        partes = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", ast.strip()) if p.strip()]
        if partes:
            cierres[partes[-1].lower()] += 1

for c, n in cierres.items():
    if n >= 3:
        print(f"[ALERTA] cierre repetido {n}x: {c}")
        errores += 1

print(f"Total pares: {total} | Hallazgos: {errores}")
sys.exit(1 if errores else 0)
