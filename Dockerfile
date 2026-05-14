FROM nvcr.io/nvidia/tritonserver:23.12-py3

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model_repository /models
COPY client /workspace/client
COPY profiling /workspace/profiling

EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/models", "--metrics-port=8002"]
