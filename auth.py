from fastapi import Header, HTTPException
import os

def verify_token(
    x_api_key: str = Header(...)
):
    expected = os.getenv("API_TOKEN")

   

    if x_api_key != expected:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )