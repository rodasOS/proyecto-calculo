import os
import pickle
from dotenv import load_dotenv
load_dotenv()

from pdf_loader import obtener_chunks
from rank_bm25 import BM25Okapi

INDEX_FILE = os.path.join(os.path.dirname(__file__), "bm25_index.pkl")


def crear_indice():
    chunks = obtener_chunks()
    print(f"✅ Obtenidos {len(chunks)} chunks")

    textos = [chunk.page_content for chunk in chunks]
    metadatos = [{"source": chunk.metadata.get("source", "desconocido"), "page": chunk.metadata.get("page", 0)} for chunk in chunks]

    bm25 = BM25Okapi(textos)
    
    with open(INDEX_FILE, "wb") as f:
        pickle.dump({"bm25": bm25, "metadatos": metadatos, "textos": textos}, f)
    
    print(f"✅ Índice BM25 creado y guardado en {INDEX_FILE}")
    return bm25, metadatos, textos


def cargar_indice():
    if not os.path.exists(INDEX_FILE):
        return crear_indice()
    
    with open(INDEX_FILE, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["metadatos"], data["textos"]


if __name__ == "__main__":
    crear_indice()
    print("✅ Índice creado exitosamente")