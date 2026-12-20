FROM python:3.9-slim

WORKDIR /code

# Copy requirements and install dependencies with CPU-only PyTorch extra index
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /code/requirements.txt

# Copy application files
COPY . .

EXPOSE 7860

# Respect Render's dynamic $PORT while defaulting to 7860 for Hugging Face Spaces
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
