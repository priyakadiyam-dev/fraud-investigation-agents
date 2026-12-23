FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --uid 10001 --create-home app
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY knowledge ./knowledge
RUN pip install --no-cache-dir -e ".[bedrock,kafka]"
# Train at build time so the image holds one fixed model version.
RUN python -m fraudops.pipeline build && mkdir -p /data && chown app /data
ENV FRAUDOPS_DATABASE=/data/cases.db
USER 10001
EXPOSE 8000
CMD ["uvicorn", "--factory", "fraudops.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
