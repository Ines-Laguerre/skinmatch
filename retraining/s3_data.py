"""Accès S3 du réentraînement : photos labellisées et date du dernier réentraînement."""

import json
import os
from datetime import datetime
from pathlib import Path

import boto3

IMAGES_PREFIX = "images/"
STATE_KEY = "retraining/state.json"


def s3_client():
    return boto3.client("s3", region_name=os.environ["AWS_REGION"])


def bucket_name() -> str:
    return os.environ["S3_BUCKET"]


def download_images(client, bucket: str, dest: Path) -> int:
    """Copie images/<label>/<fichier> vers dest/<label>/<fichier> (format de --extra-data-dir)."""
    pages = client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=IMAGES_PREFIX
    )
    count = 0
    for page in pages:
        for obj in page.get("Contents", []):
            target = dest / obj["Key"].removeprefix(IMAGES_PREFIX)
            target.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, obj["Key"], str(target))
            count += 1
    return count


def write_state(client, bucket: str, trained_at: datetime) -> None:
    """Les photos reçues après cette date compteront comme nouvelles (voir le monitoring du logger)."""
    body = json.dumps({"last_trained_at": trained_at.isoformat()})
    client.put_object(
        Bucket=bucket, Key=STATE_KEY, Body=body, ContentType="application/json"
    )
