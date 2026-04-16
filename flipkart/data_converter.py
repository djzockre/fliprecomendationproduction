import pandas as pd
from langchain_core.documents import Document

class DataConverter:
    def __init__(self,file_path:str):
        # 📁 Guarda la ruta del archivo CSV que contiene los productos y sus reseñas.
        self.file_path = file_path

    def convert(self):
        # 📖 Lee todo el CSV para indexar toda la informacion disponible del producto.
        df = pd.read_csv(self.file_path).fillna("")

        # 🔄 Convierte cada fila en un `Document` enriquecido.
        # `page_content` contiene toda la informacion textual relevante
        # y `metadata` conserva los campos estructurados para filtros o ranking.
        docs = [
            Document(
                page_content=(
                    f"Product ID: {row['product_id']}\n"
                    f"Product Title: {row['product_title']}\n"
                    f"Rating: {row['rating']}\n"
                    f"Summary: {row['summary']}\n"
                    f"Review: {row['review']}"
                ),
                metadata={
                    "product_id": str(row["product_id"]),
                    "product_name": str(row["product_title"]),
                    "rating": str(row["rating"]),
                    "summary": str(row["summary"]),
                    "review": str(row["review"]),
                },
            )
            for _, row in df.iterrows()
        ]

        # ✅ Devuelve la lista de documentos lista para usarse en el pipeline de LangChain.
        return docs
