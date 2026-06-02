# Asistente RAG de Soporte Técnico — MineCatalog

## 1. Descripción del proyecto

Sistema de soporte técnico automatizado para MineCatalog que responde preguntas usando exclusivamente documentación interna. Aplica búsqueda semántica con FAISS para recuperar los fragmentos más relevantes y GPT-4o-mini para generar respuestas precisas y contextualizadas. El sistema **nunca inventa información**: si la respuesta no está en la documentación, lo declara explícitamente.

---

## 2. Arquitectura

```
Usuario
  │
  │  POST { "question": "..." }
  ▼
n8n (Docker, puerto 5679)          ← orquestador del flujo, expone el webhook
  │
  │  POST /query
  ▼
FastAPI (Python, puerto 8000)      ← normaliza texto, coordina RAG + OpenAI
  │
  ├──▶ RAGEngine (FAISS local)     ← genera embedding, busca top-K por cosine sim
  │         │
  │         └── OpenAI Embeddings API  (text-embedding-3-small, 1536 dims)
  │
  └──▶ OpenAI Chat API             ← genera respuesta con el contexto recuperado
            │
            └── GPT-4o-mini
  │
  ▼
n8n → Usuario: { "answer": "...", "sources": [...], "found": true }
```

**Componentes:**

| Componente | Tecnología | Puerto |
|---|---|---|
| Orquestador de flujo | n8n (Docker) | 5679 |
| API REST | FastAPI + uvicorn | 8000 |
| Índice vectorial | FAISS (IndexFlatIP) | local |
| Embeddings | OpenAI `text-embedding-3-small` | — |
| Generación | OpenAI GPT-4o-mini | — |
| UI de prueba | HTML/CSS/JS estático | — |

---

## 3. Requisitos previos

- **Python 3.10 o superior** (probado con 3.14 en Windows 11)
- **Docker Desktop** instalado y corriendo
- **API key de OpenAI** (`sk-...`) con acceso a `text-embedding-3-small` y `gpt-4o-mini`
- Puerto **5679** libre para n8n
- Puerto **8000** libre para la API Python

---

## 4. Instalación paso a paso

### 1. Clonar el repositorio

```bash
git clone <url-del-repo> "Prueba Tecnica"
cd "Prueba Tecnica"
```

### 2. Configurar variables de entorno

```bash
cp .env.example .env
```

Editar `.env` y completar `OPENAI_API_KEY`:

```
OPENAI_API_KEY=sk-proj-...
```

### 3. Levantar n8n con Docker

```bash
docker-compose up -d
```

Verifica que el contenedor esté corriendo:

```bash
docker ps
# → n8n-unilink   n8nio/n8n   ...   0.0.0.0:5679->5678/tcp
```

> **Nota:** si el puerto 5679 ya está ocupado por otra instancia de n8n, cambiar `N8N_PORT=5679` en el `.env` por otro puerto disponible (ej: 5680) y volver a correr `docker-compose up -d`.

### 4. Instalar dependencias Python

```bash
pip install -r python/requirements.txt
```

### 5. Generar el índice FAISS

Lee los documentos de `/docs`, los divide en chunks, genera embeddings y construye el índice vectorial:

```bash
# Windows PowerShell
$env:PYTHONUTF8=1
py python/ingest.py
```

```bash
# Linux / macOS
python python/ingest.py
```

Salida esperada:

```
INFO — === Iniciando ingesta ===
INFO — Leyendo Documentación 1.pdf …
INFO — Leyendo Documentación 2.txt …
INFO — Leyendo Documentación 3.md …
INFO — Leyendo Documentación 4.json …
INFO — Total chunks: 8
INFO — Generando embeddings …
INFO — Índice guardado: .../vector_store/index.faiss (8 chunks)
INFO — === Ingesta completada ===
```

### 6. Levantar la API Python

```powershell
# Windows PowerShell — desde la raíz del proyecto
$env:PYTHONUTF8=1; $env:PYTHONPATH="C:\Users\ingfa\Desktop\Prueba Técnica\python"; py -m uvicorn python.api:app --port 8000
```

```bash
# Linux / macOS — desde la raíz del proyecto
PYTHONPATH="$(pwd)/python" uvicorn python.api:app --port 8000
```

> **Nota:** el `PYTHONPATH` es necesario para que Python encuentre los módulos `error_handler`, `rag` y `prompts` cuando se corre desde la raíz. En Windows, reemplazá la ruta por la que corresponda a tu máquina.

### 7. Importar el workflow en n8n

1. Abrir `http://localhost:5679` y completar el setup inicial
2. Ir a **Workflows → Import from file**
3. Seleccionar `n8n/workflow.json`
4. Hacer clic en el botón **Publish** arriba a la derecha para activar el workflow. El punto verde confirma que está activo y escuchando.

---

## 5. Uso

### Via API directa (Python en puerto 8000)

```bash
# Verificar que el servidor está activo
curl http://localhost:8000/health
# → {"status":"ok"}

# Hacer una consulta
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué hago si hay un código de material duplicado?"}'
```

### Via n8n webhook (puerto 5679)

```bash
curl -X POST http://localhost:5679/webhook/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué significa el error ERR-AUTH-001?"}'
```

Respuesta esperada:

```json
{
  "answer": "El código ERR-AUTH-001 indica credenciales incorrectas...",
  "sources": ["Documentación 3.md", "Documentación 4.json"],
  "found": true
}
```

Cuando no hay información disponible:

```json
{
  "answer": "No encontré información sobre ese tema en la documentación.",
  "sources": [],
  "found": false
}
```

### UI de prueba

Abrir `test_ui.html` desde la raíz del proyecto directamente en el navegador (doble clic). Requiere que n8n esté corriendo en el puerto 5679 y la API Python en el 8000.

---

## 6. Estructura del proyecto

```
Prueba Tecnica/
│
├── docs/                        ← Documentación fuente (no modificar)
│   ├── Documentación 1.pdf      ← Manual de usuario
│   ├── Documentación 2.txt      ← Guía de errores comunes
│   ├── Documentación 3.md       ← Catálogo de códigos de error
│   └── Documentación 4.json     ← Base de conocimiento estructurada
│
├── python/
│   ├── ingest.py                ← Parte 1: lectura, limpieza, chunking, embeddings, indexación FAISS
│   ├── rag.py                   ← Parte 3: búsqueda semántica top-K con filtros absoluto y relativo
│   ├── prompts.py               ← Parte 4: construcción de prompts system + user para OpenAI
│   ├── api.py                   ← Parte 5: FastAPI con endpoints /query y /health
│   ├── error_handler.py         ← Parte 6: manejo centralizado de errores HTTP
│   └── requirements.txt         ← Dependencias Python
│
├── n8n/
│   └── workflow.json            ← Workflow n8n importable (Webhook → HTTP Request → Respond)
│
├── vector_store/                ← Generado por ingest.py (no subir a git)
│   ├── index.faiss              ← Índice vectorial FAISS
│   └── metadata.pkl             ← Texto, fuente y chunk_index por cada vector
│
├── test_ui.html                 ← Interfaz de chat de prueba (single-file, sin dependencias)
├── docker-compose.yml           ← Levanta n8n en puerto 5679 (independiente de otras instancias)
├── .env.example                 ← Plantilla de variables de entorno (sin valores reales)
├── .env                         ← Variables reales (no subir a git — en .gitignore)
├── .gitignore
└── README.md
```

---

## 7. Variables de entorno

| Variable | Descripción | Default |
|---|---|---|
| `OPENAI_API_KEY` | API key de OpenAI. Si está vacía, se usa el fallback de sentence-transformers | — (requerida) |
| `OPENAI_MODEL` | Modelo de chat para la generación de respuestas | `gpt-4o-mini` |
| `OPENAI_TIMEOUT` | Timeout en segundos para llamadas a OpenAI | `30` |
| `API_HOST` | Host en el que escucha la API FastAPI | `0.0.0.0` |
| `API_PORT` | Puerto de la API FastAPI | `8000` |
| `CHUNK_SIZE` | Tamaño objetivo de cada chunk en tokens aproximados | `300` |
| `CHUNK_OVERLAP` | Solapamiento entre chunks consecutivos en tokens | `50` |
| `TOP_K_RESULTS` | Cantidad máxima de chunks a recuperar por búsqueda | `5` |
| `SIMILARITY_THRESHOLD` | Score mínimo absoluto para considerar un chunk relevante | `0.35` |
| `N8N_PORT` | Puerto del contenedor n8n en el host | `5679` |

---

## 8. Notas técnicas

### Threshold de similitud

El parámetro `SIMILARITY_THRESHOLD` controla el score mínimo de similitud coseno para que un chunk se considere relevante. Se aplican **dos umbrales en cascada**:

1. **Absoluto** (`SIMILARITY_THRESHOLD = 0.35`): si el mejor chunk no lo supera, se responde con `found: false` sin llamar a OpenAI.
2. **Relativo (70 % del mejor score)**: de los chunks que superan el absoluto, solo se retienen los que tienen score ≥ 70 % del mejor. Evita incluir fuentes marginalmente relacionadas cuando un documento claramente domina la respuesta.

Valores de referencia:

| Método de embedding | `SIMILARITY_THRESHOLD` recomendado |
|---|---|
| OpenAI `text-embedding-3-small` | `0.35` |
| `sentence-transformers/all-MiniLM-L6-v2` | `0.42` |

### Fallback de embeddings

Si `OPENAI_API_KEY` no está definida en `.env`, tanto `ingest.py` como `rag.py` usan automáticamente `sentence-transformers/all-MiniLM-L6-v2` como modelo local. El modelo se descarga una sola vez y se cachea en `~/.cache/huggingface/`.

> **Importante:** el método de embedding del índice y de las queries debe ser el mismo. Si cambiás `OPENAI_API_KEY` después de haber corrido `ingest.py` sin ella, o viceversa, hay que regenerar el índice ejecutando `py python/ingest.py` nuevamente.

### Workaround FAISS en Windows con rutas no-ASCII

FAISS en Windows no soporta rutas con caracteres no-ASCII (como la ñ en "Prueba Técnica"). El proyecto resuelve esto con `os.chdir()` al directorio del índice antes de leer/escribir, usando solo el nombre de archivo relativo:

```python
prev_dir = os.getcwd()
os.chdir(VECTOR_STORE_DIR)
try:
    faiss.write_index(index, "index.faiss")  # ruta relativa, sin non-ASCII
finally:
    os.chdir(prev_dir)
```

### Encoding en Windows (PowerShell)

En Windows con PowerShell, los caracteres especiales (ñ, tildes) pueden mostrarse rotos en la consola debido al encoding `cp1252`. Los datos enviados y recibidos por la API están en UTF-8 correcto. Para ver los logs limpios:

```powershell
# desde la raíz del proyecto
$env:PYTHONUTF8=1; $env:PYTHONPATH="C:\Users\ingfa\Desktop\Prueba Técnica\python"; py -m uvicorn python.api:app --port 8000
```

---

## 9. Alternativa gratuita con NVIDIA NIM

NVIDIA NIM expone una API compatible con el formato OpenAI, por lo que se puede usar como reemplazo directo de GPT sin cambiar nada del código de prompts ni de manejo de errores.

### Cómo configurarlo

**1. Registrarse y obtener la API key (sin tarjeta de crédito)**

1. Ir a [https://build.nvidia.com](https://build.nvidia.com)
2. Crear una cuenta gratuita (o ingresar con cuenta existente)
3. En el panel, ir a **API Keys → Generate Key**
4. Copiar la key con formato `nvapi-...`

El plan gratuito incluye **1.000 requests/mes** con acceso a modelos como Llama 3.1, Mistral y Gemma.

**2. Actualizar el `.env`**

```env
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxx
NVIDIA_MODEL=meta/llama-3.1-8b-instruct
```

**3. Reiniciar la API**

```powershell
# Desde la raíz del proyecto
$env:PYTHONUTF8=1; $env:PYTHONPATH="C:\Users\ingfa\Desktop\Prueba Técnica\python"; py -m uvicorn python.api:app --port 8000
```

Al arrancar verás en los logs:

```
INFO — Proveedor LLM activo: NVIDIA
```

Y en cada request:

```
INFO — │ Proveedor: nvidia  |  modelo: meta/llama-3.1-8b-instruct
```

### Modelos NVIDIA NIM recomendados

| Modelo | Descripción |
|---|---|
| `meta/llama-3.1-8b-instruct` | Rápido, buena calidad para soporte técnico (default) |
| `meta/llama-3.1-70b-instruct` | Mayor calidad, más lento |
| `mistralai/mistral-7b-instruct-v0.3` | Alternativa liviana |

Para ver todos los modelos disponibles: [https://build.nvidia.com/explore/discover](https://build.nvidia.com/explore/discover)

### Cómo funciona el switch internamente

La función `_build_llm_client()` en `api.py` construye el cliente según `LLM_PROVIDER`. Ambos proveedores usan la misma librería `openai` — la única diferencia es la `base_url` y la API key:

```python
if LLM_PROVIDER == "nvidia":
    client = OpenAI(
        api_key=NVIDIA_API_KEY,
        base_url="https://integrate.api.nvidia.com/v1",  # endpoint NIM
        timeout=OPENAI_TIMEOUT,
    )
    return client, NVIDIA_MODEL

# openai (default)
client = OpenAI(api_key=OPENAI_API_KEY, timeout=OPENAI_TIMEOUT)
return client, OPENAI_MODEL
```

El resto del código — prompts, validaciones, logging, manejo de errores — no cambia porque ambas APIs tienen el mismo contrato de request/response.

---

## 10. Decisiones de diseño

### ¿Por qué FAISS?

FAISS (Facebook AI Similarity Search) permite búsqueda por similitud coseno en milisegundos sobre colecciones pequeñas-medianas sin necesidad de base de datos externa. Para este caso de uso (< 10.000 chunks), `IndexFlatIP` con vectores L2-normalizados ofrece búsqueda exacta con latencia < 5 ms. No requiere servidor, se persiste como un solo archivo en disco y es trivialmente redeployable.

Alternativas consideradas: Pinecone, Weaviate, pgvector — descartadas por requerir infraestructura adicional innecesaria para esta escala.

### ¿Por qué OpenAI Embeddings?

`text-embedding-3-small` produce vectores de 1536 dimensiones con alta calidad semántica en español, superando a los modelos open-source de tamaño comparable. Los scores de similitud coseno resultantes son más altos y discriminativos que los de `sentence-transformers`, permitiendo umbrales más ajustados (0.35 vs. 0.42).

El fallback a `sentence-transformers/all-MiniLM-L6-v2` garantiza que el sistema funcione offline o sin API key, aunque con menor precisión semántica.

### ¿Por qué n8n?

n8n actúa como capa de orquestación entre el cliente (UI, Slack, email, etc.) y la API Python, sin que la API necesite conocer los detalles de cada canal de entrada. Permite:

- Agregar autenticación, rate limiting o logging sin modificar la API.
- Conectar otros sistemas (CRM, tickets, notificaciones) al mismo flujo de respuesta.
- Exponer el webhook en un dominio público con tunnel integrado.

El diseño es independiente: el contenedor `n8n-unilink` corre en el puerto 5679 con volumen propio, sin interferir con otras instancias de n8n que pueda haber en el sistema.
