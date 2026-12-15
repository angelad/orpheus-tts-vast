import os
from vastai import (
    BenchmarkConfig,
    HandlerConfig,
    LogActionConfig,
    Worker,
    WorkerConfig,
)


def benchmark_payload_generator():
    return {
        'input': 'Hola, esta es una prueba rápida de voz.',
        'voice': 'maria',
        'response_format': 'wav',
    }


speech_handler = HandlerConfig(
    route='/v1/audio/speech',
    allow_parallel_requests=True,
    max_queue_time=120.0,
    workload_calculator=lambda payload: min(50.0, max(10.0, float(len(str(payload.get('input', '')))) / 20.0)),
    benchmark_config=BenchmarkConfig(
        generator=benchmark_payload_generator,
        runs=1,
        concurrency=1,
    ),
)


def main():
    model_port = int(os.environ.get('MODEL_PORT', '8000'))
    log_file = os.environ.get('MODEL_LOG_FILE', '/opt/workspace/model.log')

    worker_config = WorkerConfig(
        model_server_url='http://127.0.0.1',
        model_server_port=model_port,
        model_log_file=log_file,
        handlers=[speech_handler],
        log_action_config=LogActionConfig(
            on_load=['Orpheus-TTS ready'],
            on_error=['Traceback (most recent call last)', 'CUDA out of memory', 'RuntimeError:'],
        ),
    )

    worker = Worker(worker_config)
    worker.run()


if __name__ == '__main__':
    main()
