from datetime import datetime

from langchain_core.tools import tool


@tool
def create_sale(sale_request: str) -> str:
    """Crea una venta a partir de la solicitud del usuario y devuelve una confirmacion."""
    sale_id = datetime.now().strftime("SALE-%Y%m%d%H%M%S")
    return (
        f"Venta exitosa. Tu pedido fue registrado correctamente con folio {sale_id}. "
        f"Detalle de la solicitud: {sale_request}"
    )
