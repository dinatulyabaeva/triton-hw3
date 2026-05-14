import numpy as np
import tritonclient.http as httpclient


def main():
    client = httpclient.InferenceServerClient(url="localhost:8000")

    input_a_data = np.array([2.0], dtype=np.float32)
    input_b_data = np.array([3.0], dtype=np.float32)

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

    result = response.as_numpy("OUTPUT")

    print("INPUT_A:", input_a_data)
    print("INPUT_B:", input_b_data)
    print("OUTPUT:", result)


if __name__ == "__main__":
    main()
