from pydantic import BaseModel
from typing import List, Optional, Dict
class TransitReq(BaseModel):
    t: List[float]; y: List[float]
    yerr: Optional[List[float]] = None
    meta: Optional[Dict] = None
