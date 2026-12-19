"""Оценка грейда ИТ-вакансии из заголовка, описания, направления и стажа."""

import json
import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated
from uuid import uuid4

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pipeline import predict
from pydantic import BaseModel, ConfigDict, Field, model_validator
from vacancy_grade import MODEL

log = logging.getLogger(MODEL)
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())
Years = Annotated[float, Field(strict=True, ge=0, le=80, multiple_of=1)]


class Vacancy(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True, str_min_length=1)

    title: str = Field(max_length=200)
    description_text: str = Field(max_length=12000)
    it_area: str = Field(max_length=64)
    experience_min: Years
    experience_max: Years | None = None

    @model_validator(mode='after')
    def check_experience(self):
        if self.experience_max is not None and self.experience_max < self.experience_min:
            raise ValueError('Верхняя граница стажа меньше нижней')
        return self


class Prediction(BaseModel):
    grade: str
    model_version: str
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    champion = mlflow.MlflowClient().get_model_version_by_alias(MODEL, 'champion')
    app.state.version = str(champion.version)
    app.state.model = mlflow.pyfunc.load_model(f'models:/{MODEL}/{champion.version}')
    yield


app = FastAPI(title='Грейд ИТ-вакансии', lifespan=lifespan)


@app.middleware('http')
async def log_request(request: Request, call_next):
    start = perf_counter()
    request_id = uuid4().hex
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers['X-Request-ID'] = request_id
    log.info(json.dumps({
        'request_id': request_id,
        'route': getattr(request.scope.get('route'), 'path', None),
        'model_version': request.app.state.version,
        'status': response.status_code,
        'latency_ms': round((perf_counter() - start) * 1000, 2),
        'input_chars': getattr(request.state, 'input_chars', None),
        'prediction': getattr(request.state, 'grade', None),
    }))
    return response


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, error: RequestValidationError):
    issue = error.errors()[0]
    return JSONResponse(status_code=422, content={
        'request_id': request.state.request_id,
        'detail': issue['msg'],
        'field': issue['loc'][-1],
    })


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/version')
def version(request: Request):
    return {'model': MODEL, 'model_version': request.app.state.version}


@app.post('/predict')
def predict_grade(vacancy: Vacancy, request: Request) -> Prediction:
    request.state.input_chars = len(vacancy.title) + len(vacancy.description_text) + len(vacancy.it_area)
    try:
        grade = predict(request.app.state.model, pd.DataFrame([vacancy.model_dump()])).iat[0]
    except Exception as exc:
        raise HTTPException(status_code=503, detail='Ошибка прогноза модели') from exc
    request.state.grade = grade
    return Prediction(grade=grade, model_version=request.app.state.version, request_id=request.state.request_id)
