import concurrent.futures
import time

import numpy as np
import tritonclient.http as httpclient


def send_request(i):
    client = httpclient.InferenceServerClient(url="localhost:8000")

    input_a_data = np.array([float(i)], dtype=np.float32)
    input_b_data = np.array([1.0], dtype=np.float32)

    input_a = httpclient.InferInput("INPUT_A", input_a_data.shape, "FP32")
    input_b = httpclient.InferInput("INPUT_B", input_b_data.shape, "FP32")

    input_a.set_data_from_numpy(input_a_data)
    input_b.set_data_from_numpy(input_b_data)

    output = httpclient.InferRequestedOutput("OUTPUT")

    response = client.infer(
        model_name="add_model",
        inputs=[input_a, input_b],
        outputs=[output],
    )

    return response.as_numpy("OUTPUT")[0]


def main():
    requests_count = 100
    workers_count = 10

    start = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers_count) as executor:
        results = list(executor.map(send_request, range(requests_count)))

    elapsed = time.time() - start

    print(f"Sent requests: {requests_count}")
    print(f"Workers: {workers_count}")
    print(f"Elapsed time: {elapsed:.4f} sec")
    print(f"First 10 results: {results[:10]}")


if __name__ == "__main__":
    main()
