FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    BIND_HOST=0.0.0.0 DATA_DIR=/data
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && groupadd -g 10001 optimiser \
    && useradd -u 10001 -g optimiser --no-create-home optimiser \
    && mkdir /data && chown optimiser:optimiser /data
COPY heatpump ./heatpump
USER optimiser
EXPOSE 8080
ENTRYPOINT ["python", "-m", "heatpump"]
