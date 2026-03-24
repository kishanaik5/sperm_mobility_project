import logging
import os
import uuid
from io import BytesIO

import boto3
import botocore.exceptions as boto_exc
from fastapi import HTTPException
from starlette import status

logger = logging.getLogger(__name__)


class S3Service:
    def __init__(
        self,
        s3_bucket: str,
        region_name: str = "ap-south-1",
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
    ):
        self.s3_bucket = s3_bucket
        try:
            if aws_access_key_id and aws_secret_access_key:
                self.s3 = boto3.client(
                    "s3",
                    region_name=region_name,
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                )
            else:
                # Fallback to IAM role / environment
                self.s3 = boto3.client("s3", region_name=region_name)
        except boto_exc.BotoCoreError as e:
            raise HTTPException(status_code=500, detail=f"S3 init failed: {e}")

    @staticmethod
    async def generate_filename(filename: str) -> str:
        """Appends an 8-char UUID hex suffix before the extension."""
        base, ext = os.path.splitext(filename)
        return f"{base}_{uuid.uuid4().hex[:8]}{ext}"

    async def upload_seman_video(
        self, file_data: bytes, file_name: str, content_type: str
    ) -> dict:
        """
        Upload raw video bytes to the public bucket under seman_videos/.
        Returns {"url": "<presigned_url>", "object_key": "<key>"}
        """
        unique_name = await self.generate_filename(file_name)
        object_key = f"seman_videos/{unique_name}"
        try:
            file_obj = BytesIO(file_data)
            self.s3.upload_fileobj(
                file_obj, self.s3_bucket, object_key,
                ExtraArgs={"ContentType": content_type},
            )
            # Use the custom CDN directly. 
            # (We avoid generate_presigned_url because those expire in 15 mins and break the DB record)
            url = f"https://cdn.gausampurna.co/{object_key}"
            return {"url": url, "object_key": object_key}
        except boto_exc.ClientError as e:
            raise HTTPException(status_code=500, detail=f"S3 upload failed: {e}")


__all__ = ["S3Service"]
