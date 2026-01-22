import requests
import streamlit as st
from fastapi import FastAPI
from pydantic import BaseModel
from src.inference import summarize
from src.logger import logger

logger.info("App started.")

app = FastAPI()

API_URL = "http://localhost:8000/"


st.set_page

class Dialogue(BaseModel):
    text: str


@app.post("/summarize")
def summarize_dialogue(dialogue: Dialogue):
    return {"summary": summarize(dialogue.text)}