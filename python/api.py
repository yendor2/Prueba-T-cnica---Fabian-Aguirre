"""
api.py — Parte 5: FastAPI REST API.

Expone el motor RAG como servicio HTTP consumible por n8n u otro cliente.

Endpoints:
    GET  /health  → ``{ "status": "ok" }``
    POST /query   → ``{ "answer": str, "sources": [str], "found": bool }``

Flujo de una request a /query:
    1. Normalización del texto (NFC + lowercase + strip).
    2. Validación de pregunta no vacía.
    3. Recuperación de chunks semánticos vía RAGEngine (FAISS).
    4. Generación de respuesta vía LLM (OpenAI o NVIDIA NIM según LLM_PROVIDER).
    5. Retorno de respuesta + fuentes deduplicadas ordenadas por score.

Proveedores LLM soportados (configurar en .env con ``LLM_PROVIDER``):
    - ``openai``  → api.openai.com, modelos GPT (default)
    - ``nvidia``  → integrate.api.nvidia.com/v1, modelos Llama/Mistral gratuitos

Ambas APIs son compatibles con el formato OpenAI, por lo que el resto del
código (prompts, error handling, logging) no cambia entre proveedores.

El RAGEngine se pre-carga en el evento ``startup`` para que el primer
request no sufra la latencia de carga del índice FAISS (~1–2 s).
"""

import logging
import os
import time
import unicodedata

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()

from error_handler import (
    handle_empty_question,
    handle_faiss_not_initialized,
    handle_no_results,
    handle_openai_error,
    handle_timeout,
)
from prompts import build_system_prompt, build_user_prompt
from rag import RAGEngine, RAGResult

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración desde .env
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_TIMEOUT: float = float(os.getenv("OPENAI_TIMEOUT", "30"))

# Proveedor LLM: "openai" (default) o "nvidia"
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai").lower().strip()
NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL: str = os.getenv("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct")
NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"

# Proveedores válidos — usados para validación temprana al arrancar
_VALID_PROVIDERS = {"openai", "nvidia"}

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MineCatalog RAG API",
    description="Asistente de soporte técnico con recuperación semántica de documentación.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# RAG Engine — se inicializa una sola vez al arrancar el servidor
# ---------------------------------------------------------------------------
_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    """Devuelve la instancia global del RAGEngine, cargándola si no está lista.

    Returns:
        Instancia de ``RAGEngine`` con el índice FAISS ya cargado.

    Raises:
        RuntimeError: si el índice no existe (ingest.py no fue ejecutado).
    """
    global _engine
    if _engine is None:
        _engine = RAGEngine()
        _engine.load()
    return _engine


@app.on_event("startup")
async def startup_event() -> None:
    """Pre-carga el índice FAISS al iniciar para que el primer request no tenga latencia extra."""
    # Loguear el proveedor LLM activo para que el operador pueda verificarlo al arrancar
    log.info("Proveedor LLM activo: %s", LLM_PROVIDER.upper())
    if LLM_PROVIDER not in _VALID_PROVIDERS:
        log.warning(
            "LLM_PROVIDER='%s' no reconocido. Valores válidos: %s",
            LLM_PROVIDER,
            ", ".join(sorted(_VALID_PROVIDERS)),
        )
    try:
        get_engine()
        log.info("RAGEngine inicializado correctamente.")
    except Exception as exc:
        log.error("Error inicializando RAGEngine: %s", exc)
        # El servidor arranca igual; el error se retorna al cliente en /query con 503.


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """Cuerpo de la request POST /query.

    Attributes:
        question: pregunta del usuario en lenguaje natural.
    """
    question: str


class QueryResponse(BaseModel):
    """Respuesta del endpoint POST /query.

    Attributes:
        answer: respuesta generada por el modelo, o mensaje de "no encontrado".
        sources: lista de nombres de archivos fuente, ordenados por relevancia.
        found: ``True`` si se encontró información relevante en la documentación.
    """
    answer: str
    sources: list[str]
    found: bool


# ---------------------------------------------------------------------------
# Normalización de texto de entrada
# ---------------------------------------------------------------------------

def _normalize_question(text: str) -> str:
    """Normaliza el texto de la pregunta antes de generar su embedding.

    Aplica tres transformaciones para que variantes ortográficas del mismo
    concepto produzcan embeddings más cercanos entre sí:

    1. **NFC unicode**: recompone secuencias de caracteres compuestos
       (ej.: ``e + ́`` → ``é``). Estandariza tildes que distintos sistemas
       operativos o teclados pueden representar de formas distintas.
    2. **Lowercase**: reduce la variación por capitalización
       (``ERR-AUTH-001`` y ``err-auth-001`` son el mismo concepto).
    3. **Strip de espacios extra**: elimina dobles espacios y espacios
       al inicio/fin que no aportan semántica.

    Args:
        text: pregunta original recibida del cliente.

    Returns:
        Texto normalizado, listo para ser embebido.
    """
    # NFC estandariza la representación unicode de tildes y caracteres compuestos
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    # Colapsar múltiples espacios/tabs/newlines en un solo espacio
    text = " ".join(text.split())
    return text


# ---------------------------------------------------------------------------
# Helper OpenAI
# ---------------------------------------------------------------------------

def _build_llm_client():
    """Construye el cliente LLM según ``LLM_PROVIDER`` definido en ``.env``.

    Ambos proveedores usan la librería ``openai`` porque NVIDIA NIM expone
    una API compatible con el formato OpenAI (mismo contrato, distinta URL).

    Returns:
        Tupla ``(client, model)`` lista para llamar a ``chat.completions.create``.

    Raises:
        ValueError: si el proveedor no es reconocido o falta la API key.
    """
    from openai import OpenAI

    if LLM_PROVIDER not in _VALID_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER='{LLM_PROVIDER}' no es válido. "
            f"Valores aceptados: {', '.join(sorted(_VALID_PROVIDERS))}."
        )

    if LLM_PROVIDER == "nvidia":
        if not NVIDIA_API_KEY:
            raise ValueError(
                "NVIDIA_API_KEY no está definida en el archivo .env. "
                "Registrate en https://build.nvidia.com para obtener una key gratuita."
            )
        # NVIDIA NIM usa la misma librería openai con base_url distinta
        client = OpenAI(
            api_key=NVIDIA_API_KEY,
            base_url=NVIDIA_BASE_URL,
            timeout=OPENAI_TIMEOUT,
        )
        return client, NVIDIA_MODEL

    # Provider: openai (default)
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY no está definida en el archivo .env. "
            "Completá el valor para obtener respuestas generadas por IA."
        )
    client = OpenAI(api_key=OPENAI_API_KEY, timeout=OPENAI_TIMEOUT)
    return client, OPENAI_MODEL


def _call_llm(system_prompt: str, user_prompt: str) -> str:
    """Llama al LLM configurado y retorna el texto generado.

    Selecciona el proveedor (OpenAI o NVIDIA NIM) según ``LLM_PROVIDER`` en
    ``.env``. Reintenta automáticamente una vez ante ``APITimeoutError``.
    En el segundo timeout o ante cualquier otro error, delega a
    ``error_handler`` que lanza HTTPException 503 con mensaje amigable.

    Args:
        system_prompt: instrucciones de comportamiento para el modelo.
        user_prompt: contexto RAG + pregunta del usuario.

    Returns:
        Texto de la respuesta generada por el modelo, sin espacios en los extremos.

    Raises:
        ValueError: si falta la API key del proveedor activo o el proveedor no es válido.
        HTTPException 503: ante timeout persistente u otro error de la API.
    """
    from openai import APITimeoutError

    client, model = _build_llm_client()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    log.info("│ Proveedor: %s  |  modelo: %s", LLM_PROVIDER, model)

    for attempt in range(1, 3):  # máximo 2 intentos
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()
        except APITimeoutError as exc:
            if attempt == 1:
                log.warning("Timeout del LLM (%s) — reintentando (intento 2/2)…", LLM_PROVIDER)
                time.sleep(1)
                continue
            handle_timeout(exc)  # segundo timeout → 503
        except Exception as exc:
            handle_openai_error(exc)  # cualquier otro error → 503


def _no_llm_answer(chunks_text: str) -> str:
    """Genera una respuesta de fallback cuando no hay API key configurada.

    En lugar de fallar silenciosamente, muestra los fragmentos relevantes
    encontrados en la documentación para que el usuario igualmente obtenga
    información útil.

    Args:
        chunks_text: contexto crudo formateado como ``[fuente]\\ntexto``.

    Returns:
        Mensaje explicativo con los fragmentos embebidos.
    """
    provider_label = "OpenAI" if LLM_PROVIDER == "openai" else "NVIDIA NIM"
    return (
        f"No hay una API key de {provider_label} configurada. "
        "A continuación te muestro los fragmentos relevantes encontrados en la documentación:\n\n"
        + chunks_text
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    """Verifica que el servidor esté activo.

    Usado por n8n y otros clientes para comprobar disponibilidad del servicio
    antes de enviar requests, y como endpoint de healthcheck en CI/CD.

    Returns:
        ``{"status": "ok"}`` siempre que el servidor esté corriendo.
    """
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Recibe una pregunta, recupera contexto relevante y genera una respuesta.

    Flujo:
      1. Valida la pregunta (no vacía)             → error_handler.handle_empty_question
      2. Verifica que RAGEngine esté disponible     → error_handler.handle_faiss_not_initialized
      3. Busca chunks relevantes con FAISS
      4. Sin chunks → respuesta directa             → error_handler.handle_no_results
      5. Arma prompts y llama a OpenAI
      6. Retorna respuesta + fuentes
    """
    t_start = time.perf_counter()

    # 1. Validar pregunta
    handle_empty_question(request.question)
    question = _normalize_question(request.question)

    log.info("┌─ QUERY ─────────────────────────────────────")
    log.info("│ Pregunta : %s", question)

    # 2. Verificar RAGEngine
    try:
        engine = get_engine()
    except Exception as exc:
        handle_faiss_not_initialized(exc)

    # 3. Recuperar chunks
    t_rag = time.perf_counter()
    rag_result: RAGResult = engine.query(question)
    t_rag_ms = (time.perf_counter() - t_rag) * 1000

    if rag_result.found and rag_result.chunks:
        best_score = rag_result.chunks[0].score
        log.info("│ RAG      : %d chunks encontrados  |  mejor score: %.4f  |  %.0f ms",
                 len(rag_result.chunks), best_score, t_rag_ms)
        for i, c in enumerate(rag_result.chunks, 1):
            log.info("│   [%d] score=%.4f  fuente=%s", i, c.score, c.source)
    else:
        log.info("│ RAG      : 0 chunks relevantes (bajo umbral)  |  %.0f ms", t_rag_ms)

    # 4. Sin chunks relevantes
    no_result = handle_no_results(rag_result.chunks if rag_result.found else [])
    if no_result is not None:
        t_total_ms = (time.perf_counter() - t_start) * 1000
        log.info("│ Resultado: sin información en docs")
        log.info("└─ TOTAL: %.0f ms ─────────────────────────────", t_total_ms)
        return QueryResponse(**no_result)

    # Deduplicar fuentes ordenadas por score descendente (primer chunk de cada fuente)
    seen: dict[str, float] = {}
    for chunk in rag_result.chunks:
        if chunk.source not in seen:
            seen[chunk.source] = chunk.score
    sources = sorted(seen, key=lambda s: seen[s], reverse=True)

    # 5. Armar prompts y llamar a OpenAI
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(question, rag_result.chunks)

    t_llm = time.perf_counter()
    try:
        answer = _call_llm(system_prompt, user_prompt)
    except ValueError as exc:
        # Sin API key o proveedor mal configurado: devolvemos el contexto crudo como fallback
        log.warning("LLM no disponible (%s): %s", LLM_PROVIDER, exc)
        raw_context = "\n\n".join(
            f"[{chunk.source}]\n{chunk.text}" for chunk in rag_result.chunks
        )
        answer = _no_llm_answer(raw_context)
    t_llm_ms = (time.perf_counter() - t_llm) * 1000

    t_total_ms = (time.perf_counter() - t_start) * 1000
    log.info("│ OpenAI   : %.0f ms  |  fuentes: %s", t_llm_ms, sources)
    log.info("└─ TOTAL: %.0f ms ─────────────────────────────", t_total_ms)

    # 6. Respuesta final
    return QueryResponse(answer=answer, sources=sources, found=True)


# ---------------------------------------------------------------------------
# Handler de errores no controlados
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.error("Error no controlado en %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Error interno del servidor. Intentá de nuevo."},
    )
