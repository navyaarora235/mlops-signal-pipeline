# Use the suggested official clean Python lightweight runtime base image
FROM python:3.9-slim

# Set an explicit working directory inside the container
WORKDIR /app

# Copy dependency mappings first to optimize layer caching
COPY requirements.txt .

# Install the necessary python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy all local project assets into the container image
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Define the precise, parameter-free CLI command that runs on container launch
CMD ["python", "run.py", "--input", "data.csv", "--config", "config.yaml", "--output", "metrics.json", "--log-file", "run.log"]