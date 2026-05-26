import os
from dotenv import load_dotenv
load_dotenv()

from vector_store import cargar_indice


def buscar_contexto(query, k=4):
    bm25, metadatos, textos = cargar_indice()
    
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    
    resultados = []
    for idx in top_indices:
        resultados.append({
            "text": textos[idx],
            "source": metadatos[idx]["source"],
            "score": scores[idx]
        })
    
    return resultados


def obtener_contexto_formateado(query, k=4):
    resultados = buscar_contexto(query, k)
    contexto = "\n\n".join([
        f"[Fuente: {doc['source']}]\n{doc['text']}"
        for doc in resultados
    ])
    return contexto


if __name__ == "__main__":
    pregunta = input("Escribe una pregunta de prueba: ")
    contexto = obtener_contexto_formateado(pregunta)
    print(f"\nContexto encontrado ({len(contexto)} chars):")
    print(contexto[:500] + "...")