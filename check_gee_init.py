"""Headless Google Earth Engine initialization check reading GEE_PROJECT_ID from .env."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class _GEESettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )
    gee_project_id: str | None = None


def _diagnose_error(exc: BaseException, project_id: str) -> str:
    msg = str(exc).lower()
    if (
        "has not been used in project" in msg
        or "it is disabled" in msg
        or "service_disabled" in msg
        or ("earthengine.googleapis.com" in msg and "disabled" in msg)
    ):
        return (
            f"Earth Engine API is disabled for project '{project_id}'. "
            "Enable Google Earth Engine API in Google Cloud Console "
            "(APIs & Services -> Library -> Google Earth Engine API)."
        )
    if (
        "not registered" in msg
        or "noncommercial" in msg
        or "code.earthengine.google.com/register" in msg
        or ("project" in msg and "register" in msg)
    ):
        return (
            f"Project '{project_id}' is not registered for Earth Engine access. "
            "Register it for noncommercial access at https://code.earthengine.google.com/register."
        )
    if (
        "serviceusage.services.use" in msg
        or "serviceusageconsumer" in msg
        or "does not have required permission to use project" in msg
    ):
        return (
            f"Active runtime credentials lack Service Usage permission on project '{project_id}'. "
            f"Run `earthengine authenticate` (followed by `earthengine set_project {project_id}`), "
            "set GOOGLE_APPLICATION_CREDENTIALS to a service account JSON key with Earth Engine access, "
            f"or grant roles/serviceusage.serviceUsageConsumer in IAM for '{project_id}'."
        )
    if (
        "credentials" in msg
        or "authenticate" in msg
        or "please authorize" in msg
        or "default credentials" in msg
        or "refresherror" in msg
    ):
        return (
            "Missing Earth Engine credentials. Run `earthengine authenticate` interactively "
            f"(and `earthengine set_project {project_id}`), or set GOOGLE_APPLICATION_CREDENTIALS "
            "to a service account JSON key."
        )
    return f"Earth Engine initialization failed for project '{project_id}': {exc}"


def main() -> int:
    env_path = Path(".env")
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)

    settings = _GEESettings()
    project_id = (os.environ.get("GEE_PROJECT_ID") or settings.gee_project_id or "").strip()
    if not project_id:
        print("FAIL: GEE_PROJECT_ID is missing or empty in .env and process environment.")
        return 1

    os.environ["GEE_PROJECT_ID"] = project_id
    print(f"Loaded GEE_PROJECT_ID via pydantic-settings/dotenv (configured=True, length={len(project_id)}).")

    try:
        import ee
        from google.auth.exceptions import GoogleAuthError
    except ImportError as exc:
        print(f"FAIL: earthengine-api is not installed ({exc}).")
        return 1

    try:
        # Safe headless check: never invoke ee.Authenticate(); pass explicit project=.
        ee.Initialize(project=os.environ["GEE_PROJECT_ID"])
        print("PASS: ee.Initialize(project=os.environ['GEE_PROJECT_ID']) succeeded.")
        return 0
    except (ee.EEException, GoogleAuthError, OSError, RuntimeError, ValueError) as exc:
        print("FAIL: ee.Initialize(project=os.environ['GEE_PROJECT_ID']) failed.")
        print(f"Raw Error : {exc}")
        print(f"Exact Fix : {_diagnose_error(exc, project_id)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
