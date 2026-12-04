"""Stockage S3 des logs : seul module du projet qui détient les identifiants AWS."""

import json
import os

import boto3
from botocore.exceptions import ClientError


class S3Storage:
    def __init__(self, bucket: str, region: str) -> None:
        # Identifiants lus par boto3 dans AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY.
        self.client = boto3.client("s3", region_name=region)
        self.bucket = bucket

    @classmethod
    def from_env(cls) -> "S3Storage":
        return cls(os.environ["S3_BUCKET"], os.environ["AWS_REGION"])

    def put_json(self, key: str, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=body, ContentType="application/json"
        )

    def put_bytes(self, key: str, content: bytes, content_type: str) -> None:
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=content, ContentType=content_type
        )

    def get_json(self, key: str) -> dict | None:
        """Renvoie None si la clé n'existe pas."""
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise
        return json.loads(body)

    def list_keys(self, prefix: str) -> list[str]:
        """Toutes les clés sous un préfixe (S3 renvoie au plus 1 000 clés par page)."""
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        return [obj["Key"] for page in pages for obj in page.get("Contents", [])]

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)
