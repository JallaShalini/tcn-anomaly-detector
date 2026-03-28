# Base image
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies required by the app and healthcheck
RUN apt-get update \
	&& apt-get install -y --no-install-recommends curl \
	&& rm -rf /var/lib/apt/lists/* \
	&& pip install --upgrade pip

# Install Python dependencies
COPY requirements.txt ./
RUN pip install -r requirements.txt

# Copy project source
COPY . .

# Default Streamlit port (can be overridden via environment)
ENV STREAMLIT_SERVER_PORT=8501
EXPOSE 8501

# Use the configured port and listen on all interfaces
CMD ["sh", "-c", "streamlit run app/main.py --server.port=${STREAMLIT_SERVER_PORT:-8501} --server.address=0.0.0.0"]
