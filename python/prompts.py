"""
prompts.py — Parte 4: Prompt engineering para OpenAI.

Construye los mensajes ``system`` y ``user`` que se envían al modelo de chat.

Diseño:
- El prompt de sistema establece el rol de asistente técnico y la restricción
  clave: responder ÚNICAMENTE con el contexto provisto, sin inventar información.
- El prompt de usuario combina los chunks recuperados por RAGEngine con la
  pregunta original, numerados y etiquetados con su fuente de origen.

Separar la construcción de prompts en este módulo facilita ajustar el
comportamiento del modelo sin tocar la lógica de la API.
"""

from typing import List
from rag import RetrievedChunk


def build_system_prompt() -> str:
    """Construye el prompt de sistema para el asistente de soporte MineCatalog.

    Define el rol, las restricciones y el comportamiento esperado del modelo:
    - Responder solo con información del contexto provisto.
    - Indicar explícitamente cuando la información no está disponible.
    - Usar el mismo idioma que el usuario.
    - Presentar pasos en orden si el contexto los contiene.

    Returns:
        String con las instrucciones del sistema, listo para el rol ``"system"``.
    """
    return (
        "Eres un asistente de soporte técnico para MineCatalog.\n"
        "Respondé ÚNICAMENTE basándote en la documentación proporcionada en el contexto.\n"
        "Si la información no está en el contexto, indicá explícitamente: "
        "'No tengo información sobre ese tema en la documentación disponible.'\n"
        "No inventes soluciones, pasos ni detalles que no estén en el contexto.\n"
        "Sé claro, conciso y usá el mismo idioma que el usuario.\n"
        "Si el contexto contiene pasos o instrucciones, presentalos en orden."
    )


def build_user_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Arma el mensaje de usuario combinando los chunks recuperados y la pregunta.

    Cada chunk incluye su fuente para que el modelo pueda referenciarla
    y para que el caller pueda armar la lista de sources en la respuesta.

    Args:
        question: pregunta original del usuario
        chunks:   lista de RetrievedChunk devuelta por RAGEngine.query()

    Returns:
        Mensaje formateado listo para enviarse como rol 'user' a OpenAI.
    """
    if not chunks:
        # No debería llegar acá si el caller verifica found=True, pero por seguridad:
        context_block = "No hay contexto disponible."
    else:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[Fragmento {i} — Fuente: {chunk.source}]\n{chunk.text}"
            )
        context_block = "\n\n".join(parts)

    return (
        f"Contexto de la documentación:\n"
        f"{context_block}\n\n"
        f"Pregunta del usuario:\n"
        f"{question}"
    )
