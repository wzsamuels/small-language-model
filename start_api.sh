#!/bin/bash

# 1. Navigate to the project directory
cd /home/ubuntu/small-language-model/

# 2. Activate the virtual environment
source venv/bin/activate

# 3. Start the FastAPI server on the local loopback
exec uvicorn api:app --host 127.0.0.1 --port 8000
