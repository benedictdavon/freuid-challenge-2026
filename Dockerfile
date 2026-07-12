FROM python:3.10.18-slim-bookworm@sha256:445b9efb2c047a7ccdb30d293fd6b1aa0f62a55062dc2b69051df91e10848749

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/submissions \
    TMPDIR=/submissions \
    TEMP=/submissions \
    TMP=/submissions \
    XDG_CACHE_HOME=/submissions/.cache \
    TORCH_HOME=/submissions/.cache/torch \
    HF_HOME=/submissions/.cache/huggingface \
    MPLCONFIGDIR=/submissions/.cache/matplotlib \
    FREUID_OUTPUT_ROOT=/submissions

WORKDIR /app

COPY requirements.lock ./requirements.lock
RUN python -m pip install --disable-pip-version-check --no-cache-dir \
      --require-hashes --requirement requirements.lock

COPY freuid_repro/ ./freuid_repro/
COPY prepare_submission.py ./prepare_submission.py
COPY assets/ ./assets/

RUN python -c "from freuid_repro.validation import verify_asset_manifest; print(verify_asset_manifest('/app/assets'))"

# The organizer mounts an arbitrary host output directory without UID mapping.
# Root runtime keeps that exact bind-mount contract writable; the image remains
# read-only in the strengthened run except for the /submissions mount.
ENTRYPOINT ["python", "/app/prepare_submission.py"]
