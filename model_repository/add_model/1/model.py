import time

import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    """Simple Triton Python backend model.

    The model receives two FP32 tensors and returns their sum.
    It also exposes two custom metrics:
    - COUNTER: total processing time in seconds
    - GAUGE: current number of active inference requests
    """

    def initialize(self, args):
        self.total_time_family = pb_utils.MetricFamily(
            name="add_model_total_processing_time_seconds",
            description="Total processing time of add_model inference requests in seconds",
            kind=pb_utils.MetricFamily.COUNTER,
        )

        self.active_requests_family = pb_utils.MetricFamily(
            name="add_model_active_requests",
            description="Current number of active add_model inference requests",
            kind=pb_utils.MetricFamily.GAUGE,
        )

        self.total_time_metric = self.total_time_family.Metric(
            labels={"model": "add_model"}
        )

        self.active_requests_metric = self.active_requests_family.Metric(
            labels={"model": "add_model"}
        )

    def execute(self, requests):
        responses = []

        for request in requests:
            self.active_requests_metric.increment(1)
            start_time = time.time()

            try:
                input_a = pb_utils.get_input_tensor_by_name(request, "INPUT_A")
                input_b = pb_utils.get_input_tensor_by_name(request, "INPUT_B")

                a = input_a.as_numpy()
                b = input_b.as_numpy()

                result = (a + b).astype(np.float32)

                output_tensor = pb_utils.Tensor("OUTPUT", result)
                inference_response = pb_utils.InferenceResponse(
                    output_tensors=[output_tensor]
                )
                responses.append(inference_response)

            finally:
                processing_time = time.time() - start_time
                self.total_time_metric.increment(processing_time)
                self.active_requests_metric.increment(-1)

        return responses

    def finalize(self):
        print("Cleaning up add_model")
