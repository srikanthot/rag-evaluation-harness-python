# Runs the harness as a job: docker run --rm -v $PWD/runs:/app/runs agenteval run --target http://host.docker.internal:8000/chat
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md gates.json ./
COPY agenteval ./agenteval
COPY datasets ./datasets
COPY baselines ./baselines
RUN pip install --no-cache-dir ".[llm]"
RUN useradd --create-home app && chown -R app /app
USER app
ENTRYPOINT ["agenteval"]
CMD ["demo"]
