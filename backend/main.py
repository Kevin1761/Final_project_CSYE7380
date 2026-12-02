
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
from fastapi import FastAPI
from backend.router.interface import router
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")

@app.get("/fastapi")
def home():
    return {"message": "Hello FastAPI!"}



        
    

