FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir poetry
COPY pyproject.toml poetry.lock* /app/
RUN poetry config virtualenvs.create false && poetry install --no-interaction --no-ansi
COPY src /app/src
COPY configs /app/configs
EXPOSE 8000
CMD ["uvicorn","src.serving.api:app","--host","0.0.0.0","--port","8000"]
