FROM python:3.11-slim

RUN apt-get update \
  && apt-get install -y --no-install-recommends libgomp1 tini \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

ENV DATA_DIR=/data
ENV OUTPUT_DIR=/output
ENV MODEL_DIR=/models
ENV SEED=322

ENTRYPOINT ["/usr/bin/tini","--"]
CMD ["python","-m","src.run"]
