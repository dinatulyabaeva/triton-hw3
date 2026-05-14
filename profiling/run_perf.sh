#!/bin/bash

perf_analyzer \
  -m add_model \
  -u localhost:8000 \
  --concurrency-range 1:16:2 \
  --input-data random
