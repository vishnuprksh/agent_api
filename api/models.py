from pydantic import BaseModel
from typing import Union, List, Optional, Dict, Any, Literal


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ImagePart(BaseModel):
    type: Literal["image"]
    data: str  # base64 encoded
    mime_type: str


class Tool(BaseModel):
    type: str


class InteractionRequest(BaseModel):
    agent: str = "agent"
    input: Union[str, List[Union[TextPart, ImagePart]]]
    environment: Optional[Union[str, Dict[str, Any]]] = None
    tools: Optional[List[Tool]] = None
    model: Optional[str] = None


class InteractionResponse(BaseModel):
    id: str
    output_text: str
    environment_id: Optional[str] = None
