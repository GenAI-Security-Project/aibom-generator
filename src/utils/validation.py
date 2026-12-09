"""
CycloneDX Schema Validation for AIBOM Generator.

Delegates to cyclonedx-python-lib's built-in JsonValidator which bundles the
official CycloneDX SNAPSHOT schemas and handles all sub-schema references
"""

import json
import logging
from typing import Any

from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonValidator

logger = logging.getLogger(__name__)

_validator = JsonValidator(SchemaVersion.V1_6)


def _format_validation_error(error: Any) -> str:
    message = getattr(error, "message", None)
    if message is None:
        message = str(error)
    else:
        message = str(message)

    for path_attr in ("data_path", "path", "json_path", "absolute_path", "relative_path"):
        try:
            path = getattr(error, path_attr)
        except Exception:  # nosec B112
            continue

        if path is None:
            continue

        if isinstance(path, str):
            location = path
        else:
            try:
                location = ".".join(str(part) for part in path)
            except TypeError:
                location = str(path)

        return f"[{location or 'root'}] {message}"

    return message


def validate_aibom(aibom: dict[str, Any], strict: bool = False) -> tuple[bool, list[str]]:
    """
    Validate an AIBOM against the CycloneDX 1.6 schema.

    Args:
        aibom: The AIBOM dictionary to validate.
        strict: Unused — kept for interface compatibility.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    try:
        errors = _validator.validate_str(json.dumps(aibom), all_errors=True)
        if errors is None:
            return True, []
        messages = [_format_validation_error(e) for e in errors]
        return False, messages
    except Exception as e:
        logger.warning("Validation failed unexpectedly: %s", e)
        return False, [str(e)]


def get_validation_summary(aibom: dict[str, Any]) -> dict[str, Any]:
    """Get a summary of schema validation results."""
    is_valid, errors = validate_aibom(aibom)
    return {
        "valid": is_valid,
        "error_count": len(errors),
        "errors": errors[:10] if not is_valid else [],
    }
