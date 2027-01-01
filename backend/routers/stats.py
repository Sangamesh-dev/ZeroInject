from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from db.database import get_db
from db import crud
from models.schemas import StatsResponse

from security import require  # noqa: E402

router = APIRouter(dependencies=[Depends(require("admin"))])


@router.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    return crud.get_stats(db)
