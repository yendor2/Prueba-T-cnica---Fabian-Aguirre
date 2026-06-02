"""
ingest.py — Parte 1: Ingesta de documentación.

Lee todos los archivos de /docs (.txt, .md, .pdf, .json), limpia el texto,
divide en chunks de ~300 tokens con solapamiento de ~50 tokens, genera embeddings
con ``text-embedding-3-small`` de OpenAI (o ``sentence-transformers`` como fallback
si OPENAI_API_KEY no está definida) y guarda el índice FAISS en /vector_store/.

Uso:
    python python/ingest.py

Nota: si cambiás el método de embedding (OpenAI ↔ sentence-transformers),
debés volver a ejecutar este script para regenerar el índice; de lo contrario,
las dimensiones del índice y de las queries no van a coincidir.
"""

import os
import re
import json
import pickle
import logging
from pathlib import Path
from typing import List, Tuple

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
DOCS_DIR = BASE_DIR / "docs"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.pkl"

# ---------------------------------------------------------------------------
# Configuración (sobreescribible con variables de entorno)
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))       # tokens aprox.
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))  # tokens aprox.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM_OPENAI = 1536
EMBEDDING_DIM_ST = 384  # all-MiniLM-L6-v2


# ===========================================================================
# 1. LECTURA DE DOCUMENTOS
# ===========================================================================

def read_txt(path: Path) -> str:
    """Lee un archivo .txt en UTF-8 con fallback a latin-1.

    Args:
        path: ruta al archivo .txt.

    Returns:
        Contenido del archivo como string.
    """
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def read_md(path: Path) -> str:
    """Lee un archivo .md como texto plano (sin parsear Markdown).

    Args:
        path: ruta al archivo .md.

    Returns:
        Contenido del archivo como string.
    """
    return read_txt(path)


def read_pdf(path: Path) -> str:
    """Extrae texto de un PDF usando pdfplumber; fallback a PyPDF2.

    Args:
        path: ruta al archivo .pdf.

    Returns:
        Texto extraído de todas las páginas, separado por saltos de línea.

    Raises:
        ImportError: si ninguna de las dos librerías está instalada.
    """
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n".join(text_parts)
    except ImportError:
        pass

    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
    except ImportError as exc:
        raise ImportError(
            "Instalá pdfplumber o PyPDF2: pip install pdfplumber"
        ) from exc


def read_json(path: Path) -> str:
    """Convierte un JSON a texto plano legible para el modelo.

    Aplana recursivamente objetos y arrays en líneas ``clave: valor``,
    lo que permite al modelo entender la estructura sin JSON literal.

    Args:
        path: ruta al archivo .json.

    Returns:
        Representación textual del JSON, una entrada por línea.
    """
    data = json.loads(path.read_text(encoding="utf-8"))

    def _flatten(obj, prefix="") -> List[str]:
        lines = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                lines.extend(_flatten(v, f"{prefix}{k}: "))
        elif isinstance(obj, list):
            for item in obj:
                lines.extend(_flatten(item, prefix))
        else:
            lines.append(f"{prefix}{obj}")
        return lines

    return "\n".join(_flatten(data))


READERS = {
    ".txt": read_txt,
    ".md": read_md,
    ".pdf": read_pdf,
    ".json": read_json,
}


def load_documents() -> List[Tuple[str, str]]:
    """Recorre DOCS_DIR y procesa todos los archivos según su extensión.

    Extensiones soportadas: .txt, .md, .pdf, .json.
    Cualquier otra extensión es ignorada con un aviso en el log.

    Returns:
        Lista de tuplas ``(nombre_archivo, texto_crudo)``.
    """
    docs = []
    for path in sorted(DOCS_DIR.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in READERS:
            log.warning("Extensión no soportada, omitiendo: %s", path.name)
            continue
        log.info("Leyendo %s …", path.name)
        try:
            text = READERS[ext](path)
            docs.append((path.name, text))
        except Exception as exc:
            log.error("Error leyendo %s: %s", path.name, exc)
    return docs


# ===========================================================================
# 2. LIMPIEZA DE TEXTO
# ===========================================================================

def clean_text(text: str) -> str:
    """Normaliza el texto eliminando ruido antes del chunking.

    Limpia:
    - BOM y bytes nulos que algunos extractores de PDF introducen.
    - Caracteres de control (excepto newline y tab).
    - Espacios múltiples en la misma línea.
    - Más de dos líneas en blanco consecutivas.

    Args:
        text: texto crudo extraído del documento.

    Returns:
        Texto normalizado, listo para dividir en chunks.
    """
    # BOM y null bytes
    text = text.replace("﻿", "").replace("\x00", "")
    # Saltos de línea Windows
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Caracteres de control excepto \n y \t
    text = re.sub(r"[\x01-\x08\x0b-\x0c\x0e-\x1f\x7f]", " ", text)
    # Espacios múltiples en una línea
    text = re.sub(r"[ \t]+", " ", text)
    # Más de dos saltos de línea seguidos
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ===========================================================================
# 3. CHUNKING
# ===========================================================================

def _approx_tokens(text: str) -> int:
    """Estima la cantidad de tokens de un texto.

    Usa la heurística ``1 token ≈ 4 caracteres`` válida para español e inglés.
    No es exacta, pero es suficiente para el chunking por tamaño aproximado.

    Args:
        text: texto a estimar.

    Returns:
        Cantidad aproximada de tokens.
    """
    return len(text) // 4


def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Divide el texto en chunks de tamaño aproximado con solapamiento.

    Opera a nivel de palabras (no caracteres) para no cortar palabras a la mitad.
    El solapamiento entre chunks consecutivos preserva el contexto en los bordes.

    Args:
        text: texto limpio a dividir.
        chunk_size: tamaño objetivo en tokens aproximados (default: CHUNK_SIZE).
        overlap: tokens de solapamiento entre chunks consecutivos (default: CHUNK_OVERLAP).

    Returns:
        Lista de strings, cada uno representando un chunk de texto.
    """
    words = text.split()
    if not words:
        return []

    # Estimación: 1 token ≈ 0.75 palabras (4 chars / ~5.3 chars por palabra)
    words_per_chunk = max(1, int(chunk_size * 0.75))
    words_overlap = max(0, int(overlap * 0.75))

    chunks = []
    start = 0
    while start < len(words):
        end = start + words_per_chunk
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        step = words_per_chunk - words_overlap
        start += max(1, step)

    return chunks


# ===========================================================================
# 4. EMBEDDINGS
# ===========================================================================

def embed_openai(texts: List[str]) -> np.ndarray:
    """Genera embeddings con ``text-embedding-3-small`` de OpenAI.

    Procesa los textos en lotes de 512 para respetar el límite de la API.

    Args:
        texts: lista de strings a embeder.

    Returns:
        Array numpy de shape ``(len(texts), 1536)``, dtype float32.
    """
    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)
    # La API acepta hasta 2048 inputs por llamada; procesamos en lotes de 512
    all_embeddings = []
    batch_size = 512
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        log.info("Embed OpenAI: lote %d/%d …", i // batch_size + 1, -(-len(texts) // batch_size))
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return np.array(all_embeddings, dtype=np.float32)


def embed_sentence_transformers(texts: List[str]) -> np.ndarray:
    """Genera embeddings con ``sentence-transformers`` como fallback local.

    Se usa cuando OPENAI_API_KEY no está definida en .env.
    El modelo ``all-MiniLM-L6-v2`` produce vectores de 384 dimensiones.
    Se descarga una sola vez y queda cacheado en ``~/.cache/huggingface/``.

    Args:
        texts: lista de strings a embeder.

    Returns:
        Array numpy de shape ``(len(texts), 384)``, dtype float32.
    """
    from sentence_transformers import SentenceTransformer

    log.info("Usando sentence-transformers como fallback …")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embeddings.astype(np.float32)


def generate_embeddings(texts: List[str]) -> np.ndarray:
    """Genera embeddings con el mejor método disponible.

    Intenta usar OpenAI primero; si OPENAI_API_KEY no está definida o la llamada
    falla, cae automáticamente a ``sentence-transformers``.

    Args:
        texts: lista de strings a embeder.

    Returns:
        Array numpy de shape ``(len(texts), dim)``, donde ``dim`` es 1536 para
        OpenAI o 384 para sentence-transformers.
    """
    if OPENAI_API_KEY:
        try:
            return embed_openai(texts)
        except Exception as exc:
            log.warning("OpenAI embeddings fallaron (%s), usando fallback.", exc)

    return embed_sentence_transformers(texts)


# ===========================================================================
# 5. INDEXACIÓN EN FAISS
# ===========================================================================

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Construye un índice FAISS de similitud coseno.

    Normaliza los vectores L2 y usa ``IndexFlatIP`` (producto interno).
    Vectores L2-normalizados + producto interno = similitud coseno exacta.

    Args:
        embeddings: array numpy de shape ``(n, dim)``, dtype float32.

    Returns:
        Índice FAISS listo para búsqueda, con los ``n`` vectores cargados.
    """
    dim = embeddings.shape[1]
    # Normalizar para cosine similarity
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(index: faiss.Index, metadata: List[dict]) -> None:
    """Guarda el índice FAISS y la metadata en /vector_store/.

    Args:
        index: índice FAISS a serializar.
        metadata: lista de dicts con ``source``, ``chunk_index``,
            ``total_chunks`` y ``text`` por cada vector del índice.
    """
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    # Workaround: FAISS en Windows no soporta rutas con caracteres no-ASCII
    # (como la ñ en "Prueba Técnica"). La solución es hacer chdir al directorio
    # del índice y usar una ruta relativa "index.faiss" en lugar de la ruta absoluta.
    prev_dir = os.getcwd()
    os.chdir(VECTOR_STORE_DIR)
    try:
        faiss.write_index(index, "index.faiss")
    finally:
        os.chdir(prev_dir)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)
    log.info("Índice guardado: %s (%d chunks)", FAISS_INDEX_PATH, index.ntotal)


# ===========================================================================
# PIPELINE PRINCIPAL
# ===========================================================================

def run_ingestion() -> None:
    """Ejecuta el pipeline completo de ingesta de documentación.

    Pasos:
        1. Lee y extrae texto de los documentos en /docs.
        2. Limpia el texto (BOM, caracteres de control, espacios múltiples).
        3. Divide en chunks de ~300 tokens con ~50 de solapamiento.
        4. Genera embeddings con OpenAI o sentence-transformers.
        5. Construye el índice FAISS y lo guarda junto a la metadata.

    Raises:
        FileNotFoundError: si el directorio /docs no existe.
        ValueError: si no hay documentos con extensión soportada en /docs.
    """
    log.info("=== Iniciando ingesta ===")
    log.info("Directorio de docs: %s", DOCS_DIR)

    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"No se encontró el directorio de docs: {DOCS_DIR}")

    # 1 & 2: Leer y limpiar
    raw_docs = load_documents()
    if not raw_docs:
        raise ValueError("No se encontraron documentos en /docs con extensión soportada.")

    # 3: Chunking con metadata
    all_chunks: List[str] = []
    all_metadata: List[dict] = []

    for filename, raw_text in raw_docs:
        clean = clean_text(raw_text)
        chunks = split_into_chunks(clean)
        log.info("  %s → %d chunks", filename, len(chunks))
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadata.append({
                "source": filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text": chunk,
            })

    log.info("Total chunks: %d", len(all_chunks))

    # 4: Embeddings
    log.info("Generando embeddings …")
    embeddings = generate_embeddings(all_chunks)
    log.info("Shape de embeddings: %s", embeddings.shape)

    # 5: Indexar y guardar
    log.info("Construyendo índice FAISS …")
    index = build_faiss_index(embeddings)
    save_index(index, all_metadata)

    log.info("=== Ingesta completada ===")


if __name__ == "__main__":
    run_ingestion()
