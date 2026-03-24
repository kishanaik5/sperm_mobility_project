"""create seman_reports table

Revision ID: a3c91f2b8d47
Revises:
Create Date: 2026-03-23 17:20:00
"""
from alembic import op
import sqlalchemy as sa

revision = 'a3c91f2b8d47'
down_revision = None   # first migration in this repo
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'seman_reports',
        sa.Column('uid',         sa.String(), nullable=False),
        sa.Column('user_id',     sa.String(), nullable=False),
        sa.Column('video_url',   sa.String(), nullable=False),
        sa.Column('status',      sa.String(), nullable=False, server_default='processing'),
        sa.Column('slide_on',    sa.Boolean(), nullable=True),
        sa.Column('zoom_level',  sa.Integer(), nullable=True),
        sa.Column('result_data', sa.JSON(), nullable=True),
        sa.Column('meta_data',   sa.JSON(), nullable=True),
        sa.Column('created_at',  sa.DateTime(timezone=True),
                  server_default=sa.text('CURRENT_TIMESTAMP'), nullable=True),
        sa.Column('updated_at',  sa.DateTime(timezone=True), nullable=True),
        sa.Column('deleted_at',  sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint('uid'),
        schema='sperm_analysis_dev'
    )


def downgrade() -> None:
    op.drop_table('seman_reports', schema='sperm_analysis_dev')
