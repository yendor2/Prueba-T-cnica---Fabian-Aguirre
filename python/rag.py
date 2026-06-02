"""
rag.py — Parte 3: Recuperación de información (RAG Engine).

Carga el índice FAISS y la metadata generados por ingest.py, recibe una pregunta,
genera su embedding (OpenAI o sentence-transformers según .env), busca los top-K
chunks más similares por similitud coseno y devuelve los resultados con fuente y score.

Dos umbrales de filtrado se aplican en la búsqueda:
- ``SIMILARITY_THRESHOLD`` (absoluto): si el mejor score no lo supera, no hay
  resultados relevantes para esa pregunta.
- Umbral relativo del 70 %: de los chunks que superan el absoluto, solo se retienen
  aquellos con score >= 70 % del mejor. Esto evita incluir fuentes marginalmente
  relevantes cuando un documento tiene claramente más contexto que el resto.
"""

import os
import pickle
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import faiss
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.pkl"

# ---------------------------------------------------------------------------
# Configuración desde .env — sin defaults inseguros para credenciales
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL: str = "text-embedding-3-small"
TOP_K: int = int(os.getenv("TOP_K_RESULTS", "5"))
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.42"))


# ---------------------------------------------------------------------------
# Tipos de retorno
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """Un chunk recuperado del índice vectorial con su contexto original.

    Attributes:
        text: contenido textual del chunk.
        source: nombre del archivo de origen (ej. ``"Documentación 3.md"``).
        chunk_index: posición del chunk dentro del documento fuente.
        score: similitud coseno contra la query (rango 0–1, mayor es mejor).
    """
    text: str
    source: str
    chunk_index: int
    score: float


@dataclass
class RAGResult:
    """Resultado completo de una búsqueda semántica.

    Attributes:
        found: ``True`` si se encontraron chunks por encima del umbral.
        chunks: lista de ``RetrievedChunk`` ordenada por score descendente.
        message: descripción legible del resultado para logging o fallback.
    """
    found: bool
    chunks: List[RetrievedChunk]
    message: str


# ===========================================================================
# CARGA DEL ÍNDICE
# ===========================================================================

class RAGEngine:
    """Motor de recuperación semántica basado en FAISS.

    Carga el índice vectorial y la metadata generados por ``ingest.py``,
    embede preguntas en tiempo real y retorna los chunks más relevantes
    según similitud coseno.

    El modelo de embedding debe coincidir con el usado en ``ingest.py``;
    si se cambia (OpenAI ↔ sentence-transformers), hay que regenerar el índice.
    """

    def __init__(self) -> None:
        self._index: Optional[faiss.Index] = None
        self._metadata: Optional[List[dict]] = None
        self._st_model = None  # instancia de SentenceTransformer, cargada lazy en el primer uso

    # ------------------------------------------------------------------
    # Inicialización
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Carga el índice FAISS y la metadata desde /vector_store/.

        Debe llamarse una vez antes de ``query()``. En ``api.py`` se invoca
        en el evento ``startup`` para que el primer request no tenga latencia extra.

        Raises:
            RuntimeError: si ``index.faiss`` o ``metadata.pkl`` no existen.
                Indica al operador que debe correr ``ingest.py`` primero.
        """
        if not FAISS_INDEX_PATH.exists():
            raise RuntimeError(
                f"Índice FAISS no encontrado en {FAISS_INDEX_PATH}. "
                "Ejecutá python/ingest.py primero para generarlo."
            )
        if not METADATA_PATH.exists():
            raise RuntimeError(
                f"Metadata no encontrada en {METADATA_PATH}. "
                "Ejecutá python/ingest.py primero para generarla."
            )

        log.info("Cargando índice FAISS desde %s …", FAISS_INDEX_PATH)
        # Workaround: FAISS en Windows no soporta rutas con caracteres no-ASCII
        # (como la ñ en "Prueba Técnica"). La solución es hacer chdir al directorio
        # del índice y pasar solo el nombre de archivo relativo a faiss.read_index().
        prev_dir = os.getcwd()
        os.chdir(VECTOR_STORE_DIR)
        try:
            self._index = faiss.read_index("index.faiss")
        finally:
            os.chdir(prev_dir)
        with open(METADATA_PATH, "rb") as f:
            self._metadata = pickle.load(f)

        log.info(
            "Índice cargado: %d chunks, dimensión %d",
            self._index.ntotal,
            self._index.d,
        )

    @property
    def is_loaded(self) -> bool:
        return self._index is not None and self._metadata is not None

    def _assert_loaded(self) -> None:
        if not self.is_loaded:
            raise RuntimeError(
                "RAGEngine no inicializado. Llamá a load() antes de usar query()."
            )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def _embed_openai(self, text: str) -> np.ndarray:
        """Genera el embedding de un texto usando OpenAI.

        Args:
            text: texto a embeder (pregunta del usuario, ya normalizada).

        Returns:
            Vector numpy de 1536 dimensiones, dtype float32.

        Raises:
            ValueError: si OPENAI_API_KEY no está definida en .env.
        """
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY no está definida en el archivo .env. "
                "Completá el valor en .env o dejá la variable vacía para usar el fallback local."
            )
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
        vec = np.array(response.data[0].embedding, dtype=np.float32)
        return vec

    def _embed_sentence_transformers(self, text: str) -> np.ndarray:
        """Genera el embedding de un texto usando sentence-transformers (fallback).

        Se usa cuando OPENAI_API_KEY no está definida. El modelo se carga una
        sola vez y se reutiliza en llamadas posteriores (instancia cacheada en
        ``self._st_model``).

        Args:
            text: texto a embeder.

        Returns:
            Vector numpy de 384 dimensiones, dtype float32.
        """
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer
            log.info("Cargando modelo sentence-transformers (fallback) …")
            # Intentar cargar desde caché local primero para evitar descarga de red
            # en entornos sin acceso a internet o en ejecuciones repetidas.
            try:
                self._st_model = SentenceTransformer(
                    "all-MiniLM-L6-v2", local_files_only=True
                )
            except Exception:
                # Si no está en caché, descargarlo (solo ocurre la primera vez)
                self._st_model = SentenceTransformer("all-MiniLM-L6-v2")
        vec = self._st_model.encode([text], convert_to_numpy=True)[0]
        return vec.astype(np.float32)

    def _embed(self, text: str) -> np.ndarray:
        """Genera el embedding de un texto con el mejor método disponible.

        Usa OpenAI si ``OPENAI_API_KEY`` está definida en ``.env``; de lo
        contrario usa sentence-transformers como fallback offline.

        Args:
            text: texto a embeder.

        Returns:
            Vector numpy (1536 dims con OpenAI, 384 dims con ST), dtype float32.
        """
        if OPENAI_API_KEY:
            try:
                return self._embed_openai(text)
            except Exception as exc:
                log.warning("OpenAI embedding falló (%s), usando fallback.", exc)
        return self._embed_sentence_transformers(text)

    # ------------------------------------------------------------------
    # Búsqueda
    # ------------------------------------------------------------------

    def query(self, question: str, top_k: int = TOP_K) -> RAGResult:
        """
        Busca los chunks más relevantes para una pregunta.

        Args:
            question: texto de la pregunta del usuario
            top_k: cantidad máxima de chunks a retornar

        Returns:
            RAGResult con found=True y los chunks si hay resultados relevantes,
            o found=False con mensaje descriptivo si no hay información suficiente.
        """
        self._assert_loaded()

        question = question.strip()
        if not question:
            return RAGResult(
                found=False,
                chunks=[],
                message="Por favor, ingresá tu pregunta.",
            )

        # Generar embedding de la pregunta
        vec = self._embed(question)

        # Normalizar L2 (igual que en ingest.py) para cosine similarity
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vec = vec.reshape(1, -1)

        # Buscar en FAISS (IndexFlatIP sobre vectores normalizados = cosine sim)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(vec, k)

        scores = scores[0]
        indices = indices[0]

        best_score = float(scores[0]) if len(scores) > 0 else 0.0

        if best_score < SIMILARITY_THRESHOLD:
            log.info(
                "Mejor score (%.3f) por debajo del umbral (%.2f) — sin resultados relevantes.",
                best_score,
                SIMILARITY_THRESHOLD,
            )
            return RAGResult(
                found=False,
                chunks=[],
                message="No encontré información sobre ese tema en la documentación.",
            )

        # Umbral relativo: solo retener chunks con score >= 70 % del mejor.
        # Evita incluir fuentes marginalmente relevantes cuando un documento
        # claramente domina la respuesta (ej.: un chunk al 60 % que agrega ruido).
        min_score = best_score * 0.70

        chunks = []
        for score, idx in zip(scores, indices):
            if idx == -1:  # FAISS rellena con -1 si k > ntotal
                continue
            if float(score) < min_score:
                continue
            meta = self._metadata[idx]
            chunks.append(
                RetrievedChunk(
                    text=meta["text"],
                    source=meta["source"],
                    chunk_index=meta["chunk_index"],
                    score=float(score),
                )
            )

        return RAGResult(
            found=True,
            chunks=chunks,
            message=f"Se encontraron {len(chunks)} chunks relevantes.",
        )


# ===========================================================================
# INSTANCIA GLOBAL (reutilizable por api.py)
# ===========================================================================

_engine: Optional[RAGEngine] = None


def get_engine() -> RAGEngine:
    """Devuelve la instancia global del RAGEngine (singleton).

    Carga el índice la primera vez que se llama y lo reutiliza en
    llamadas posteriores. Usar en ``api.py`` para evitar recargar el
    índice FAISS en cada request.

    Returns:
        Instancia de ``RAGEngine`` con el índice ya cargado.
    """
    global _engine
    if _engine is None:
        _engine = RAGEngine()
        _engine.load()
    return _engine


# ===========================================================================
# BLOQUE DE PRUEBA
# ===========================================================================

if __name__ == "__main__":
    import sys
    # Forzar UTF-8 en stdout para Windows (evita UnicodeEncodeError en cp1252)
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    engine = RAGEngine()
    engine.load()

    test_questions = [
        "¿Qué hago si hay un código de material duplicado?",
        "¿Cómo soluciono el error de credenciales incorrectas?",
        "¿Cómo instalo Windows 11?",  # no tiene respuesta en los docs
    ]

    separator = "-" * 60

    for question in test_questions:
        print(f"\n{separator}")
        print(f"PREGUNTA: {question}")
        print(separator)

        result = engine.query(question)

        if not result.found:
            print(f"RESULTADO: {result.message}")
            continue

        print(f"RESULTADO: {result.message}")
        for i, chunk in enumerate(result.chunks, 1):
            print(f"\n  [{i}] Fuente: {chunk.source}  |  Score: {chunk.score:.4f}")
            preview = chunk.text[:200].replace("\n", " ")
            print(f"       Texto: {preview}{'…' if len(chunk.text) > 200 else ''}")

    print(f"\n{separator}\n")
