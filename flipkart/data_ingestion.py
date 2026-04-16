from langchain_astradb import AstraDBVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from flipkart.data_converter import DataConverter
from flipkart.config import Config

class DataIngestor:
    def __init__(self):
        # 🤖 Inicializa el modelo de embeddings local.
        # Esto evita la incompatibilidad entre `langchain-huggingface==0.0.3`
        # y versiones nuevas de `huggingface_hub`.
        self.embedding = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)

        # 🗂️ Crea la conexión con AstraDB para guardar y consultar los vectores.
        # Cada reseña quedará indexada dentro de la colección `flipkart_database`.
        self.vstore = AstraDBVectorStore(
            embedding=self.embedding,
            collection_name="flipkart_database",
            api_endpoint=Config.ASTRA_DB_API_ENDPOINT,
            token=Config.ASTRA_DB_APPLICATION_TOKEN,
            namespace=Config.ASTRA_DB_KEYSPACE
        )

    def ingest(self,load_existing=True):
        # ♻️ Si ya existe la base vectorial, la reutiliza sin volver a cargar los datos.
        if load_existing==True:
            return self.vstore

        # 🧹 Limpia la coleccion actual para evitar mezclar embeddings viejos
        # con el nuevo esquema de indexacion.
        self.vstore.clear()

        # 📄 Convierte el archivo CSV en una lista de documentos procesables por LangChain.
        docs = DataConverter("../data/flipkart_product_review.csv").convert()

        # 📥 Inserta de nuevo todos los documentos en la base vectorial.
        self.vstore.add_documents(docs)

        # ✅ Devuelve el vector store listo para usarse en el sistema RAG.
        return self.vstore

if __name__ == "__main__":
    ingestor = DataIngestor()
    ingestor.ingest(load_existing=False)
