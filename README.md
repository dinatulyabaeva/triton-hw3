# Домашнее задание 3. Инференс модели в Triton Inference Server

## Цель работы

Цель работы — познакомиться с Triton Inference Server, запустить инференс модели через Triton, добавить кастомные метрики и провести нагрузочное тестирование с помощью Performance Analyzer и Model Analyzer.

В качестве минимального прототипа используется модель `add_model`, которая принимает два числа типа `FP32` и возвращает их сумму.


---

## Структура проекта

```text
.
├── Dockerfile
├── model_analyzer_results
├── README.md
├── requirements.txt
├── model_repository
│   └── add_model
│       ├── config.pbtxt
│       └── 1
│           └── model.py
├── client
│   ├── test_http_client.py
│   └── load_test_client.py
├── profiling
│   ├── run_perf.sh
│   └── model_analyzer_config.yaml
```

---

## Используемый backend

Для модели используется `Python backend`.

Причины выбора:

1. модель простая и легко реализуется на Python;
2. Python backend позволяет быстро добавить кастомные метрики;
3. не требуется конвертация модели в ONNX/TensorRT;
4. решение легче воспроизводится проверяющим.

Базовый Docker-образ:

```text
nvcr.io/nvidia/tritonserver:23.12-py3
```

Этот образ выбран, потому что он совместим с `numpy<2`.

---

## Описание модели

Модель называется:

```text
add_model
```

Входы модели:

| Название | Тип | Размерность |
|---|---|---|
| INPUT_A | FP32 | [1] |
| INPUT_B | FP32 | [1] |

Выход модели:

| Название | Тип | Размерность |
|---|---|---|
| OUTPUT | FP32 | [1] |

Логика модели:

```python
OUTPUT = INPUT_A + INPUT_B
```

Пример:

```text
INPUT_A = 2.0
INPUT_B = 3.0
OUTPUT = 5.0
```

---

## Кастомные метрики

В модели реализованы две кастомные метрики.

### 1. COUNTER

```text
add_model_total_processing_time_seconds
```

Метрика хранит суммарное время обработки inference-запросов моделью в секундах.

Тип метрики:

```text
COUNTER
```

### 2. GAUGE

```text
add_model_active_requests
```

Метрика показывает текущее количество запросов, которые находятся в обработке.

Тип метрики:

```text
GAUGE
```

---

## Запуск проекта

### 1. Сборка Docker-образа

```bash
docker build -t cv_mipt_hw3 .
```

### 2. Запуск Triton Inference Server

```bash
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 cv_mipt_hw3
```

После запуска в логах должно появиться, что модель `add_model` загружена.

Пример ожидаемого фрагмента логов:

```text
+-----------+---------+--------+
| Model     | Version | Status |
+-----------+---------+--------+
| add_model | 1       | READY  |
+-----------+---------+--------+
```

---

## Проверка инференса

В отдельном терминале нужно установить зависимости для клиента:

```bash
pip install -r requirements.txt
```

Затем запустить тестовый HTTP-клиент:

```bash
python client/test_http_client.py
```

Ожидаемый результат:

```text
INPUT_A: [2.]
INPUT_B: [3.]
OUTPUT: [5.]
```

Это означает, что Triton Inference Server успешно принимает HTTP-запросы и модель корректно обрабатывает входные данные.

---

## Проверка кастомных метрик

Метрики Triton доступны на порту `8002`.

Команда:

```bash
curl http://localhost:8002/metrics | findstr add_model
```

Ожидаемый пример результата:

```text
# HELP add_model_total_processing_time_seconds Total processing time of add_model inference requests in seconds
# TYPE add_model_total_processing_time_seconds counter
add_model_total_processing_time_seconds{model="add_model"} 0.000123

# HELP add_model_active_requests Current number of active add_model inference requests
# TYPE add_model_active_requests gauge
add_model_active_requests{model="add_model"} 0
```

Метрика `add_model_total_processing_time_seconds` увеличивается после каждого запроса.

Метрика `add_model_active_requests` показывает количество запросов в обработке. После завершения запросов она возвращается к 0.

---

## Дополнительная проверка под нагрузкой

Для проверки изменения метрик под нагрузкой можно запустить:

```bash
python client/load_test_client.py
```

Скрипт отправляет 100 запросов в 10 потоков.

После этого снова проверить метрики:

```bash
curl http://localhost:8002/metrics | findstr add_model
```

---

## Performance Analyzer

Для нагрузочного тестирования используется `perf_analyzer` из SDK-образа Triton.

Triton-сервер должен быть уже запущен:

```bash
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 cv_mipt_hw3
```

В отдельном терминале нужно запустить:

```bash
docker run --rm --net host nvcr.io/nvidia/tritonserver:23.12-py3-sdk perf_analyzer -m add_model -u localhost:8000 --concurrency-range 1:16:2 --input-data random

```

---

## Результаты профилирования

Ниже приведён пример таблицы результатов. 

| Конфигурация | Instance count | Лучший concurrency | Throughput, infer/sec | p99 Latency, ms | Вывод |
|---|---:|---:|---:|---:|---|
| add_model_config_default | 1 CPU | 1 | 912.9 | 1.3 | Базовая конфигурация |
| add_model_config_0 | 7 CPU | 13 | 5053.4 | 4.1 | Лучший throughput |

### Анализ результатов Performance Analyzer

Model Analyzer сравнил две конфигурации модели:

1. add_model_config_default — базовая конфигурация с одним CPU instance.
2. add_model_config_0 — конфигурация с несколькими CPU instances.

По результатам профилирования лучшую пропускную способность показала конфигурация add_model_config_0:

- Throughput: 5053.4 infer/sec
- p99 latency: 4.1 ms

Базовая конфигурация add_model_config_default показала значительно меньший throughput:

- Throughput: 912.9 infer/sec
- p99 latency: 1.3 ms

Увеличение количества instance_group позволило значительно повысить throughput модели при умеренном росте latency.

Так как модель выполняет только сложение двух чисел и работает на CPU, GPU-метрики отсутствуют, что является ожидаемым поведением.
---

## Model Analyzer

Для подбора конфигурации используется Model Analyzer.

В проекте подготовлен конфиг:

```text
profiling/model_analyzer_config.yaml
```

В конфигурации Model Analyzer сравнивались:

1. Базовая конфигурация модели:
   - `add_model_config_default`
   - 1 CPU instance

2. Конфигурация с увеличенным количеством CPU instances:
   - `add_model_config_0`
   - суммарно 7 CPU instances

### Запуск Model Analyzer

Для запуска Model Analyzer на Windows использовался Docker-контейнер с пробросом портов и volume.

Сначала был запущен контейнер в интерактивном режиме:

```bash
docker run --rm -it ^
-p 8000:8000 ^
-p 8001:8001 ^
-p 8002:8002 ^
-v "${PWD}/model_analyzer_results:/workspace/model_analyzer_results" ^
cv_mipt_hw3 bash
```

Во время запуска возникла ошибка совместимости `protobuf` и `triton-model-analyzer`:

```text
AttributeError: 'google._upb._message.FieldDescriptor' object has no attribute 'label'
```

Проблема была исправлена установкой совместимой версии protobuf:

```bash
pip install "protobuf==3.20.3"
```

После этого Model Analyzer успешно запускался.

Внутри контейнера выполнялась команда:

```bash
model-analyzer profile -f /workspace/profiling/model_analyzer_config.yaml
```

После завершения профилирования результаты автоматически экспортировались в папку:

```text
model_analyzer_results
```

Были сгенерированы:
- CSV-файлы с inference-метриками,
- HTML-отчёты с результатами профилирования.

---

## Результаты Model Analyzer

| Конфигурация | Instance count | Лучший concurrency | Throughput, infer/sec | p99 Latency, ms | Вывод |
|---|---:|---:|---:|---:|---|
| add_model_config_default | 1 CPU | 1 | 912.9 | 1.3 | Базовая конфигурация |
| add_model_config_0 | 7 CPU | 13 | 5053.4 | 4.1 | Лучшая пропускная способность |

### Анализ результатов Model Analyzer

Model Analyzer сравнил две конфигурации модели:
- `add_model_config_default` — базовая конфигурация с одним CPU instance;
- `add_model_config_0` — конфигурация с несколькими CPU instances.

По результатам профилирования лучшую пропускную способность показала конфигурация `add_model_config_0`:

- Throughput: 5053.4 infer/sec
- p99 latency: 4.1 ms

Базовая конфигурация `add_model_config_default` показала меньший throughput:

- Throughput: 912.9 infer/sec
- p99 latency: 1.3 ms

Увеличение количества instance_group позволило значительно повысить throughput модели при умеренном росте latency.

Во время профилирования Model Analyzer выводил предупреждения об отсутствии GPU-метрик:

```text
GPU output field has no data
```

Это ожидаемое поведение, поскольку модель запускалась на CPU без использования GPU.

---

## Итоговый вывод

В рамках работы был развернут Triton Inference Server с моделью `add_model` на Python backend.

Были выполнены основные требования задания:

1. Triton Inference Server запускается из Dockerfile одной командой.
2. Модель успешно обрабатывает HTTP-запросы.
3. Реализованы кастомные метрики:
   - `COUNTER` для суммарного времени обработки запросов;
   - `GAUGE` для текущего количества активных запросов.
4. Проведено нагрузочное тестирование с помощью Performance Analyzer.
5. Проведено профилирование модели с помощью Model Analyzer.
6. Выполнен сравнительный анализ нескольких конфигураций модели.

Основной вывод заключается в том, что увеличение количества CPU instances позволяет значительно повысить throughput модели. Однако для очень простой модели сложения двух чисел существенная часть времени тратится на накладные расходы Triton Server и Python backend, а не на сами вычисления.

---

## Команды для быстрой проверки

### Сборка Docker-образа

```bash
docker build -t cv_mipt_hw3 .
```

### Запуск Triton Server

```bash
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 cv_mipt_hw3
```

### Проверка инференса

В другом терминале:

```bash
pip install -r requirements.txt
python client/test_http_client.py
```

### Проверка метрик

Windows:

```bash
curl http://localhost:8002/metrics | findstr add_model
```

### Performance Analyzer

```bash
docker run --rm nvcr.io/nvidia/tritonserver:23.12-py3-sdk perf_analyzer -m add_model -u host.docker.internal:8000 --concurrency-range 1:16:2 --input-data random
```

### Model Analyzer

```bash
docker run --rm -it ^
-p 8000:8000 ^
-p 8001:8001 ^
-p 8002:8002 ^
-v "${PWD}/model_analyzer_results:/workspace/model_analyzer_results" ^
cv_mipt_hw3 bash
```

Внутри контейнера:

```bash
pip install "protobuf==3.20.3"

model-analyzer profile -f /workspace/profiling/model_analyzer_config.yaml
```
