# 🤖 Importa el modelo de Groq que se usará para reformular preguntas y generar respuestas.
import json
from collections import defaultdict

from langchain_groq import ChatGroq

# 🔗 Importa utilidades para construir una cadena RAG con recuperación de contexto.
from langchain.chains import create_history_aware_retriever,create_retrieval_chain

# 📚 Importa la función que combina documentos recuperados en un solo prompt para el modelo.
from langchain.chains.combine_documents import create_stuff_documents_chain

# 🧠 Importa herramientas para construir prompts con historial de conversación.
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

# 🛠️ Permite crear pasos personalizados dentro de la cadena.
from langchain_core.runnables import RunnableLambda

# 💬 Permite envolver la cadena para que recuerde el historial por sesión.
from langchain_core.runnables.history import RunnableWithMessageHistory

# 🗂️ Implementación simple de historial de mensajes en memoria.
from langchain_community.chat_message_histories import ChatMessageHistory

# 🧾 Tipo base usado para anotar el historial de chat.
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document

# ⚙️ Carga la configuración general del proyecto.
from flipkart.config import Config
from flipkart.tools import create_sale

class RAGChainBuilder:
    def __init__(self,vector_store):
        # 🗃️ Guarda el vector store recibido para hacer búsquedas semánticas.
        self.vector_store=vector_store

        # 🤖 Inicializa el modelo LLM que responderá usando Groq.
        # `temperature=0.5` da un balance entre creatividad y control.
        self.model = ChatGroq(model=Config.RAG_MODEL , temperature=0.5)

        # 🧠 Diccionario en memoria para guardar el historial de cada sesión de usuario.
        self.history_store={}

        # 🛒 Guarda el estado temporal del flujo de venta por sesión.
        self.pending_sale_state={}

    def _normalize_text(self, text: str) -> str:
        # 🔤 Normaliza texto para comparaciones simples.
        return " ".join(text.lower().split())

    def _extract_candidate_products(self, docs: list[Document]) -> list[str]:
        # 📦 Extrae nombres de productos unicos desde los documentos recuperados.
        products = []
        for doc in docs:
            product_name = doc.metadata.get("product_name", "").strip()
            if product_name and product_name not in products:
                products.append(product_name)
        return products

    def _aggregate_products(self, docs: list[Document]) -> list[dict]:
        # 📊 Agrupa reseñas por producto para calcular una recomendacion mas util.
        grouped_products = defaultdict(
            lambda: {
                "product_name": "",
                "product_id": "",
                "ratings": [],
                "summaries": [],
                "reviews": [],
            }
        )

        for doc in docs:
            product_name = doc.metadata.get("product_name", "").strip()
            if not product_name:
                continue

            product_data = grouped_products[product_name]
            product_data["product_name"] = product_name
            product_data["product_id"] = doc.metadata.get("product_id", "")

            rating_value = doc.metadata.get("rating", "")
            try:
                product_data["ratings"].append(float(rating_value))
            except (TypeError, ValueError):
                pass

            summary = str(doc.metadata.get("summary", "")).strip()
            review = str(doc.metadata.get("review", "")).strip()

            if summary:
                product_data["summaries"].append(summary)
            if review:
                product_data["reviews"].append(review)

        aggregated_products = []
        for product_data in grouped_products.values():
            ratings = product_data["ratings"]
            review_count = len(product_data["reviews"])
            avg_rating = sum(ratings) / len(ratings) if ratings else 0.0
            aggregated_products.append(
                {
                    "product_name": product_data["product_name"],
                    "product_id": product_data["product_id"],
                    "avg_rating": round(avg_rating, 2),
                    "review_count": review_count,
                    "top_summaries": product_data["summaries"][:3],
                    "top_reviews": product_data["reviews"][:2],
                }
            )

        aggregated_products.sort(
            key=lambda item: (item["avg_rating"], item["review_count"]),
            reverse=True,
        )
        return aggregated_products

    def _build_sale_clarification(self, products: list[str]) -> str:
        # ❓ Pide al usuario especificar cual producto quiere comprar.
        if not products:
            return (
                "Puedo ayudarte con la compra, pero primero dime el producto exacto que quieres "
                "para registrar la venta."
            )

        options = "\n".join(f"{index + 1}. {product}" for index, product in enumerate(products[:3]))
        return (
            "Antes de crear la venta necesito confirmar el producto exacto.\n"
            f"Estas son las opciones mas relevantes que encontre:\n{options}\n"
            "Escribe el nombre del producto que quieres comprar."
        )

    def _build_generic_sale_clarification(self) -> str:
        # 🧾 Pide una especificacion minima antes de sugerir productos.
        return (
            "Puedo ayudarte con la compra, pero primero necesito que me digas "
            "que producto o categoria buscas. Por ejemplo: audifonos inalambricos, "
            "headset OnePlus o realme Buds."
        )

    def _build_catalog_response(self, docs: list[Document]) -> str:
        # 🛍️ Devuelve una respuesta simple con productos sugeridos.
        products = self._extract_candidate_products(docs)
        if not products:
            return "No encontre productos en este momento, pero puedo ayudarte si me dices que categoria buscas."

        options = "\n".join(f"{index + 1}. {product}" for index, product in enumerate(products[:5]))
        return f"Estos son algunos productos disponibles que encontre:\n{options}"

    def _build_recommendation_response(self, docs: list[Document], user_input: str) -> str:
        # 🌟 Construye una recomendacion apoyandose en rating promedio y numero de reseñas.
        aggregated_products = self._aggregate_products(docs)
        if not aggregated_products:
            return "No encontre suficiente informacion para recomendarte un producto en este momento."

        top_products = aggregated_products[:3]
        recommendation_context = "\n\n".join(
            [
                (
                    f"Producto: {product['product_name']}\n"
                    f"Rating promedio: {product['avg_rating']}\n"
                    f"Numero de reseñas: {product['review_count']}\n"
                    f"Resumenes destacados: {' | '.join(product['top_summaries'])}\n"
                    f"Reseñas destacadas: {' | '.join(product['top_reviews'])}"
                )
                for product in top_products
            ]
        )

        recommendation_prompt = f"""
Eres un asistente de e-commerce.
Con base en estos productos recuperados, recomienda los mejores para la solicitud del usuario.

Solicitud del usuario:
{user_input}

Productos candidatos:
{recommendation_context}

Instrucciones:
- Responde en espanol.
- Ordena del mejor al menos recomendable.
- Explica brevemente por que destacan.
- Usa el rating promedio y el numero de reseñas como criterio principal.
- Si hay poca diferencia, mencionarlo con honestidad.
"""
        response = self.model.invoke(recommendation_prompt)
        return getattr(response, "content", str(response)).strip()

    def _plan_next_action(self, user_input: str, candidate_products: list[str] | None = None) -> dict:
        # 🧠 Usa el modelo para decidir que debe hacer con el mensaje actual
        # y, si aplica, cual producto eligio el usuario.
        options_text = "\n".join(candidate_products or []) or "sin productos candidatos"
        planner_prompt = f"""
Eres un planificador para un chatbot e-commerce.
Decide SOLO una accion para el mensaje del usuario.

Acciones validas:
- "recommend": el usuario pide una recomendacion, comparacion o pregunta por los mejores productos.
- "sale": el usuario quiere comprar y ya especifico claramente un producto.
- "clarify_sale": el usuario quiere comprar pero falta confirmar el producto exacto.
- "catalog": el usuario esta pidiendo ver productos, opciones o catalogo.
- "rag": cualquier otra consulta general.

Productos candidatos disponibles:
{options_text}

Mensaje del usuario:
{user_input}

Responde SOLO JSON valido con este formato:
{{"action":"recommend|sale|clarify_sale|catalog|rag","selected_product":"nombre exacto o vacio","show_products":true}}

Reglas:
- Usa "recommend" cuando el usuario pregunte por recomendaciones, mejores opciones, comparaciones o cual conviene mas.
- Usa "sale" solo si el usuario ya dejo claro cual producto quiere.
- Si eliges "sale", `selected_product` debe ser exactamente uno de los productos candidatos.
- Si no hay un producto exacto confirmado, usa `selected_product` vacio.
- Usa `show_products=false` cuando el mensaje sea demasiado generico y todavia no convenga sugerir productos.
"""
        try:
            response = self.model.invoke(planner_prompt)
            content = getattr(response, "content", str(response)).strip()
            parsed = json.loads(content)
            action = parsed.get("action", "rag")
            selected_product = parsed.get("selected_product", "")
            show_products = bool(parsed.get("show_products", True))
            if action in {"recommend", "sale", "clarify_sale", "catalog", "rag"}:
                if selected_product and selected_product not in (candidate_products or []):
                    selected_product = ""
                return {
                    "action": action,
                    "selected_product": selected_product,
                    "show_products": show_products,
                }
        except Exception:
            pass

        return {
            "action": "rag",
            "selected_product": "",
            "show_products": True,
        }

    def _resolve_pending_sale(self, session_id: str, user_input: str) -> str | None:
        # 🔁 Si habia una venta pendiente, intenta cerrarla con la respuesta del usuario.
        pending_state = self.pending_sale_state.get(session_id)
        if not pending_state:
            return None

        products = pending_state["products"]
        plan = self._plan_next_action(user_input, products)
        selected_product = plan["selected_product"]

        if selected_product:
            self.pending_sale_state.pop(session_id, None)
            return create_sale.invoke({"sale_request": selected_product})

        # 🧭 Si el usuario cambio de tema, se cancela la venta pendiente.
        if plan["action"] in {"catalog", "rag"}:
            self.pending_sale_state.pop(session_id, None)
            return None

        if not plan["show_products"]:
            return self._build_generic_sale_clarification()

        return self._build_sale_clarification(products)

    def _route_request(self, payload: dict, rag_chain):
        # 🚦 Decide si la solicitud debe usar la tool de venta o el flujo RAG.
        user_input = payload["input"]
        session_id = payload.get("session_id", "default-session")

        pending_sale_response = self._resolve_pending_sale(session_id, user_input)
        if pending_sale_response:
            return {"answer": pending_sale_response}

        candidate_docs = self.vector_store.similarity_search(user_input, k=5)
        candidate_products = self._extract_candidate_products(candidate_docs)
        plan = self._plan_next_action(user_input, candidate_products)
        next_action = plan["action"]

        if next_action == "recommend":
            recommendation_docs = self.vector_store.similarity_search(user_input, k=20)
            return {"answer": self._build_recommendation_response(recommendation_docs, user_input)}

        if next_action == "catalog":
            catalog_docs = candidate_docs or self.vector_store.similarity_search("productos", k=5)
            return {"answer": self._build_catalog_response(catalog_docs)}

        if next_action == "sale":
            selected_product = plan["selected_product"]

            if selected_product:
                sale_message = create_sale.invoke({"sale_request": selected_product})
                return {"answer": sale_message}

            self.pending_sale_state[session_id] = {"products": candidate_products}
            return {"answer": self._build_sale_clarification(candidate_products)}

        if next_action == "clarify_sale":
            self.pending_sale_state[session_id] = {"products": candidate_products}
            if not plan["show_products"]:
                return {"answer": self._build_generic_sale_clarification()}
            return {"answer": self._build_sale_clarification(candidate_products)}

        return rag_chain.invoke(payload)

    def _get_history(self,session_id:str) -> BaseChatMessageHistory:
        # 🆔 Si la sesión todavía no tiene historial, crea uno nuevo.
        if session_id not in self.history_store:
            self.history_store[session_id] = ChatMessageHistory()

        # ✅ Devuelve el historial asociado a esa sesión.
        return self.history_store[session_id]
    
    def build_chain(self):
        # 🔎 Crea un retriever que buscará los 3 documentos más relevantes en la base vectorial.
        retriever = self.vector_store.as_retriever(search_kwargs={"k":3})

        # ✍️ Prompt para reformular la pregunta del usuario usando el historial,
        # de modo que quede como una pregunta independiente y clara.
        context_prompt = ChatPromptTemplate.from_messages([
            ("system", "Teniendo en cuenta el historial de chat y la pregunta del usuario, rediséñela como una pregunta independiente.."),
            MessagesPlaceholder(variable_name="chat_history"), 
            ("human", "{input}")  
        ])

        # 🛍️ Prompt principal de preguntas y respuestas.
        # Le indica al modelo que responda como un bot de e-commerce
        # usando solo el contexto recuperado de títulos y reseñas.
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", """Eres un bot de comercio electrónico que responde consultas sobre productos utilizando reseñas y títulos.

Cíñete al contexto. Sé conciso y útil..\n\nCONTEXT:\n{context}\n\nQUESTION: {input}"""),
            MessagesPlaceholder(variable_name="chat_history"), 
            ("human", "{input}")  
        ])

        # 🧠 Convierte el retriever en uno sensible al historial:
        # primero reformula la pregunta y luego hace la búsqueda semántica.
        history_aware_retriever = create_history_aware_retriever(
            self.model , retriever , context_prompt
        )

        # 📄 Crea la cadena que toma los documentos recuperados
        # y se los pasa al modelo junto con el prompt de QA.
        question_answer_chain = create_stuff_documents_chain(
            self.model , qa_prompt
        )

        # 🔗 Une la recuperación de contexto con la generación de respuesta.
        rag_chain = create_retrieval_chain(
            history_aware_retriever,question_answer_chain
        )

        # 🧭 Crea una capa de enrutamiento:
        # si detecta intención de compra usa la tool de venta;
        # en cualquier otro caso usa el flujo RAG normal.
        router_chain = RunnableLambda(
            lambda payload: self._route_request(
                {
                    **payload,
                    "session_id": "user-session",
                },
                rag_chain,
            )
        )

        # 💬 Envuelve toda la cadena con manejo de historial por sesión.
        # Así el sistema puede recordar conversaciones anteriores del mismo usuario.
        return RunnableWithMessageHistory(
            router_chain,
            self._get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )
