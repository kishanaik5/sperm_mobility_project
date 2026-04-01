import uuid
import sqlalchemy as db
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.ext.asyncio import AsyncSession, AsyncEngine
from sqlalchemy.orm import sessionmaker


class BaseSchema(DeclarativeBase):
    uid        = db.Column(db.String, primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at = db.Column(db.DateTime(timezone=True), server_default=db.func.now())
    updated_at = db.Column(db.DateTime(timezone=True), onupdate=db.func.now())
    deleted_at = db.Column(db.DateTime(timezone=True), nullable=True)


class SemanReportSchema(BaseSchema):
    __tablename__ = "seman_reports"
    __table_args__ = {'schema': 'sperm_analysis_dev'}

    user_id     = db.Column(db.String, nullable=False)
    video_url   = db.Column(db.String, nullable=False)
    status      = db.Column(db.String, nullable=False, default="processing")
    # status values:  "processing" | "success" | "failed"
    slide_on    = db.Column(db.Boolean)
    zoom_level  = db.Column(db.Integer)
    result_data = db.Column(db.JSON)
    meta_data   = db.Column(db.JSON)


class SemanReportManager:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine
        self.session_factory = sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

    async def create(self, **kwargs) -> SemanReportSchema:
        async with self.session_factory() as session:
            record = SemanReportSchema(**kwargs)
            session.add(record)
            await session.commit()
            await session.refresh(record)
            return record

    async def get(self, id: str) -> SemanReportSchema | None:
        async with self.session_factory() as session:
            result = await session.execute(
                db.select(SemanReportSchema).where(SemanReportSchema.uid == id)
            )
            return result.scalar_one_or_none()

    async def get_all(self, user_id: str) -> list[SemanReportSchema]:
        async with self.session_factory() as session:
            result = await session.execute(
                db.select(SemanReportSchema)
                .where(SemanReportSchema.user_id == user_id)
                .order_by(SemanReportSchema.created_at.desc())
            )
            return list(result.scalars())

    async def update(self, report_id: str, **kwargs) -> SemanReportSchema:
        async with self.session_factory() as session:
            result = await session.execute(
                db.select(SemanReportSchema).where(SemanReportSchema.uid == report_id)
            )
            record = result.scalar_one()
            for key, val in kwargs.items():
                setattr(record, key, val)
            await session.commit()
            await session.refresh(record)
            return record


__all__ = ["SemanReportSchema", "SemanReportManager", "BaseSchema"]
