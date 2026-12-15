from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from app.services.browse import list_products
from app.services.recommend import recommend

router = APIRouter()


class RecommendRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Natural-language user query",
        examples=["I need an outfit to go to the beach this summer"],
    )
    k: int = Field(
        10,
        ge=1,
        le=50,
        description="Number of results to return",
        examples=[5],
    )
    use_llm: bool = Field(False, description="Enable LLM reranking + reasons")


class RecommendItem(BaseModel):
    id: str = Field(..., description="Product parent ASIN")
    title: Optional[str] = Field(None, description="Product title")
    price: Optional[float] = Field(None, description="Price (USD)")
    average_rating: Optional[float] = Field(None, description="Average rating")
    rating_number: Optional[int] = Field(None, description="Number of ratings")
    store: Optional[str] = Field(None, description="Store name")
    main_category: Optional[str] = Field(None, description="Main category/domain")
    image_url: Optional[str] = Field(None, description="Representative image URL")
    distance: Optional[float] = Field(
        None, description="Vector distance (smaller is more similar)"
    )
    preview: Optional[str] = Field(
        None, description="Short preview of embedded product text"
    )
    reason: Optional[str] = Field(
        None, description="LLM-generated explanation (only if use_llm=true)"
    )


class RecommendResponse(BaseModel):
    results: List[RecommendItem]


@router.get(
    "/health",
    summary="Health check",
    description="Simple service health check endpoint.",
    tags=["system"],
)
def health() -> Dict[str, str]:
    print("Health check OK")
    return {"status": "ok"}


class ProductsResponse(BaseModel):
    items: List[RecommendItem]
    total: int
    page: int
    page_size: int


@router.get(
    "/products",
    response_model=ProductsResponse,
    summary="Browse products (paginated)",
    description="Paginated catalog listing for the home screen. No embedding/LLM call.",
    tags=["catalog"],
)
def products(
    page: int = Query(1, ge=1),
    page_size: int = Query(12, ge=1, le=48),
) -> ProductsResponse:
    data = list_products(page, page_size)
    return ProductsResponse(
        items=[RecommendItem(**i) for i in data["items"]],
        total=data["total"],
        page=data["page"],
        page_size=data["page_size"],
    )


@router.post(
    "/recommend",
    response_model=RecommendResponse,
    summary="Semantic product recommendations",
    description=(
        "Returns top-K fashion products matching the natural-language query using semantic "
        "vector search, with optional LLM-based re-ranking and explanations."
    ),
    tags=["recommendation"],
    responses={
        200: {
            "description": "Recommendation results",
            "content": {
                "application/json": {
                    "example": {
                        "results": [
                            {
                                "id": "B00XXXXXXX",
                                "title": "Summer Beach Dress",
                                "price": 29.99,
                                "average_rating": 4.5,
                                "rating_number": 321,
                                "store": "FashionBrand",
                                "main_category": "AMAZON FASHION",
                                "image_url": "https://example.com/image.jpg",
                                "distance": 0.23,
                                "preview": "Title: Summer Beach Dress\nCategories: Women > Dresses",
                                "reason": "Lightweight and breathable, ideal for beach wear in summer.",
                            }
                        ]
                    }
                }
            },
        }
    },
)
def recommend_endpoint(payload: RecommendRequest) -> RecommendResponse:
    results = recommend(payload.query, payload.k, use_llm=payload.use_llm)
    return RecommendResponse(results=[RecommendItem(**r) for r in results])
