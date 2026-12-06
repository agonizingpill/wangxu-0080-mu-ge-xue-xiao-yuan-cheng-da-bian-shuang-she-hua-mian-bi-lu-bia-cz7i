"""Claim, read and submit the one supplemental survey landmark."""
from fastapi import APIRouter, Depends

from core.access import allow
from core.db import transaction
from domain import survey

router = APIRouter(prefix="/defenses", tags=["Survey landmark"])


@router.post("/{code}/survey-claim", status_code=201)
def claim(code: str, actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return survey.claim(conn, code, actor["username"])


@router.get("/{code}/survey-claim")
def read_claim(code: str, _actor=Depends(allow())):
    with transaction() as conn:
        return survey.read_claim(conn, code)


@router.post("/survey-claims/{claim_id}/readings", status_code=201)
def reading(claim_id: int, body: survey.Reading,
            actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return survey.submit(conn, claim_id, body, actor["username"])
