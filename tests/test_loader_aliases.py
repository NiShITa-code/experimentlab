"""Tests for CSV upload column aliases."""

import io

import pandas as pd

from src.data.loader import (
    FEEDBACK_REQUIREMENTS,
    apply_column_aliases,
    load_and_validate,
    validate_upload,
)


def test_feedback_upload_accepts_xquik_export_headers():
    df = pd.DataFrame(
        {
            "Tweet Text": [f"Customer feedback {index}" for index in range(12)],
            "phase": ["pre", "post"] * 6,
            "rating": [5, 4, 3, 2, 5, 4, 3, 2, 5, 4, 3, 2],
            "Tweet Created At": ["2026-01-01"] * 12,
            "Username": [f"user_{index}" for index in range(12)],
        }
    )

    normalized_df = apply_column_aliases(df, FEEDBACK_REQUIREMENTS)
    is_valid, errors, warnings = validate_upload(df, FEEDBACK_REQUIREMENTS)

    assert is_valid is True
    assert errors == []
    assert warnings == []
    assert "text" in normalized_df.columns
    assert "period" in normalized_df.columns
    assert "date" in normalized_df.columns
    assert "user_id" in normalized_df.columns


def test_load_and_validate_returns_normalized_feedback_columns():
    csv_data = io.StringIO(
        "Tweet Text,phase,rating,Tweet Created At,Username\n"
        + "\n".join(
            f"Review text {index},{'pre' if index % 2 == 0 else 'post'},5,2026-01-01,user_{index}"
            for index in range(12)
        )
    )

    loaded_df, errors, warnings = load_and_validate(csv_data, FEEDBACK_REQUIREMENTS)

    assert errors == []
    assert warnings == []
    assert loaded_df is not None
    assert "text" in loaded_df.columns
    assert "period" in loaded_df.columns
