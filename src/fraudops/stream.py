"""Kafka consumer that sends payments to the API.

Delivery is at least once: an offset is committed only after the API accepts the
message. The API ignores repeats of the same transaction id, so a redelivered
message is harmless. Messages that can never succeed go to a dead-letter topic.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Literal

import httpx

from fraudops.config import settings

log = logging.getLogger("fraudops.stream")
Outcome = Literal["ok", "dead_letter"]


def handle(raw: bytes, post: Callable[[bytes], int], sleep: Callable[[float], None] = time.sleep,
           max_wait: float = 30) -> Outcome:
    """Retry temporary failures until they clear. Reject bad messages at once."""
    wait = 0.5
    while True:
        try:
            status = post(raw)
        except httpx.TransportError:
            status = 503
        if status < 300:
            return "ok"
        if status in (400, 409, 422):
            return "dead_letter"
        if status in (401, 403):
            raise PermissionError("The API refused the consumer's key")
        log.warning("API returned %s, retrying in %.1fs", status, wait)
        sleep(wait)
        wait = min(wait * 2, max_wait)


def main() -> None:
    from confluent_kafka import Consumer, Producer

    logging.basicConfig(level=logging.INFO)
    client = httpx.Client(base_url=os.environ["FRAUDOPS_API_URL"], timeout=30, headers={
        "X-API-Key": os.environ["FRAUDOPS_INGEST_KEY"], "Content-Type": "application/json"})
    consumer = Consumer({"bootstrap.servers": settings.kafka_bootstrap, "group.id": "fraudops",
                         "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    producer = Producer({"bootstrap.servers": settings.kafka_bootstrap})
    consumer.subscribe([settings.kafka_topic])
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                log.error("Kafka error: %s", msg.error())
                continue
            outcome = handle(msg.value(),
                             lambda b: client.post("/v1/transactions", content=b).status_code)
            if outcome == "dead_letter":
                producer.produce(f"{settings.kafka_topic}.dead-letter", msg.value(), msg.key())
                if producer.flush(10):
                    raise RuntimeError("Could not write to the dead-letter topic")
            consumer.commit(msg, asynchronous=False)
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
