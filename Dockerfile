FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt
COPY src ./src
COPY tests ./tests
COPY pytest.ini .
ENV PYTHONPATH=/app/src
CMD ["python", "-m", "uvicorn", "--app-dir", "src", "api:app", "--host", "0.0.0.0", "--port", "8000"]