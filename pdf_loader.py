import os
import pickle
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

LIBROS_DIR = os.path.join(os.path.dirname(__file__), "libros")
CACHE_FILE = os.path.join(os.path.dirname(__file__), "chunks_cache.pkl")


def cargar_pdfs():
    documentos = []
    archivos_pdf = [f for f in os.listdir(LIBROS_DIR) if f.lower().endswith(".pdf")]

    if not archivos_pdf:
        raise ValueError(f"No se encontraron PDFs en {LIBROS_DIR}")

    for archivo in archivos_pdf:
        ruta = os.path.join(LIBROS_DIR, archivo)
        loader = PyPDFLoader(ruta)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = archivo
        documentos.extend(docs)

    return documentos


def dividir_en_chunks(documentos, chunk_size=800, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "]
    )
    return splitter.split_documents(documentos)


def obtener_chunks():
    if os.path.exists(CACHE_FILE):
        print("📂 Cargando chunks desde cache...")
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)
    
    print("📄 Procesando PDFs...")
    docs = cargar_pdfs()
    chunks = dividir_en_chunks(docs)
    
    print("💾 Guardando cache...")
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(chunks, f)
    
    return chunks


if __name__ == "__main__":
    try:
        chunks = obtener_chunks()
        print(f"✅ Se cargaron {len(chunks)} chunks de texto")
        if chunks:
            print(f"Ejemplo (primeros 200 chars): {chunks[0].page_content[:200]}...")
    except Exception as e:
        print(f"❌ Error: {e}")