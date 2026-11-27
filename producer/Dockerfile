FROM python:3.11-slim

LABEL org.opencontainers.image.title="fraud-producer" \
      org.opencontainers.image.description="Producteur Kafka de transactions bancaires (PaySim / synthétique)"

WORKDIR /app

# Les dépendances d'abord : cette couche est mise en cache tant que
# requirements.txt ne change pas, ce qui accélère les reconstructions.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY kafka_producer.py .

# Sorties non bufferisées, sinon les logs n'apparaissent pas dans docker logs
ENV PYTHONUNBUFFERED=1

# Utilisateur non privilégié
RUN useradd --create-home --uid 1000 appuser
USER appuser

CMD ["python", "kafka_producer.py"]
