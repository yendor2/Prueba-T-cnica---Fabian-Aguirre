"""
error_handler.py — Parte 6: Manejo centralizado de errores.

Define ``AppError`` y funciones helper para cada caso de error de la aplicación.
``api.py`` importa estas funciones en lugar de dispersar bloques try/except.

Principio: separar la detección del error (en ``api.py``) de su manejo
(aquí), y nunca exponer detalles técnicos internos al cliente HTTP.
Los errores reales se loguean completos; el cliente recibe solo mensajes
legibles con el código HTTP apropiado.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

from fastapi import HTTPException

log = logging.getLogger(__name__)


# ===========================================================================
# Tipo base
# ===========================================================================

@dataclass
class AppError:
    """Representa un error de aplicación con código HTTP y mensaje amigable.

    Attributes:
        status_code: código HTTP a retornar al cliente (ej.: 400, 503).
        detail: mensaje legible para el usuario final, sin datos técnicos.
    """
    status_code: int
    detail: str

    def as_http_exception(self) -> HTTPException:
        """Convierte el error en una ``HTTPException`` lanzable por FastAPI.

        Returns:
            ``HTTPException`` con el código y detalle de este ``AppError``.
        """
        return HTTPException(status_code=self.status_code, detail=self.detail)


# ===========================================================================
# Funciones de manejo por caso
# ===========================================================================

def handle_empty_question(question: str) -> None:
    """Valida que la pregunta no esté vacía ni sea solo espacios en blanco.

    Args:
        question: texto recibido en el campo ``question`` del request.

    Raises:
        HTTPException 400: si la pregunta está vacía o contiene solo espacios.
    """
    if not question or not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Por favor, ingresá tu pregunta.",
        )


def handle_no_results(chunks: List) -> Optional[dict]:
    """Evalúa si el RAG no encontró chunks relevantes para la pregunta.

    Args:
        chunks: lista de chunks devuelta por ``RAGEngine.query()``.
            Puede ser vacía si el score no superó el umbral de similitud.

    Returns:
        Dict con la respuesta estándar ``{ answer, sources, found: False }``
        si no hay chunks; ``None`` si hay al menos un chunk (flujo normal).
        ``api.py`` debe retornar directamente si el resultado no es ``None``.
    """
    if not chunks:
        return {
            "answer": "No encontré información sobre ese tema en la documentación.",
            "sources": [],
            "found": False,
        }
    return None


def handle_openai_error(exc: Exception) -> None:
    """Maneja errores inesperados de la API de OpenAI.

    Loguea el error real con type y mensaje para facilitar el debugging,
    pero expone al cliente solo un mensaje genérico (nunca detalles de la API).

    Args:
        exc: excepción capturada en el bloque try de ``_call_openai()``.

    Raises:
        HTTPException 503: siempre, con mensaje amigable para el usuario.
    """
    log.error("Error de OpenAI API: %s — %s", type(exc).__name__, exc)
    raise HTTPException(
        status_code=503,
        detail="Error al procesar tu consulta. Intentá de nuevo.",
    )


def handle_timeout(exc: Exception) -> None:
    """Maneja timeout persistente de la API de OpenAI tras el reintento.

    Solo se invoca desde ``_call_openai()`` en el segundo intento fallido.
    El primer timeout se reintenta silenciosamente; este indica que el servicio
    no está respondiendo en el tiempo configurado (``OPENAI_TIMEOUT`` en .env).

    Args:
        exc: ``APITimeoutError`` del segundo intento fallido.

    Raises:
        HTTPException 503: con mensaje indicando que reintente más tarde.
    """
    log.error("Timeout de OpenAI tras reintento: %s", exc)
    raise HTTPException(
        status_code=503,
        detail="La consulta tardó demasiado. Intentá de nuevo en unos segundos.",
    )


def handle_faiss_not_initialized(exc: Exception) -> None:
    """Maneja el error de RAGEngine no inicializado o índice FAISS ausente.

    Se llama cuando ``get_engine()`` falla en el endpoint /query, típicamente
    porque ``ingest.py`` no fue ejecutado y el directorio ``vector_store/`` no existe.

    Args:
        exc: excepción lanzada por ``RAGEngine.load()`` o ``get_engine()``.

    Raises:
        HTTPException 503: con mensaje que indica al operador cómo resolver el problema.
    """
    log.error("RAGEngine / FAISS no inicializado: %s", exc)
    raise HTTPException(
        status_code=503,
        detail=(
            "El servicio de búsqueda no está disponible. "
            "Verificá que el índice FAISS esté generado ejecutando: "
            "python python/ingest.py"
        ),
    )
