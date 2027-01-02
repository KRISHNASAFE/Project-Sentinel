def calculate_metrics(result: dict, client_time: float) -> dict:
    """Calculate inference metrics from an Ollama response."""

    load_time = result.get("load_duration", 0) / 1e9
    prompt_time = result.get("prompt_eval_duration", 0) / 1e9
    generation_time = result.get("eval_duration", 0) / 1e9

    generated_tokens = result.get("eval_count", 0)
    prompt_tokens = result.get("prompt_eval_count", 0)

    tokens_per_second = generated_tokens / generation_time if generation_time > 0 else 0

    return {
        "client_time": client_time,
        "load_time": load_time,
        "prompt_time": prompt_time,
        "generation_time": generation_time,
        "generated_tokens": generated_tokens,
        "prompt_tokens": prompt_tokens,
        "tokens_per_second": tokens_per_second,
        "completion_reason": result.get("done_reason", "unknown"),
    }


def display_metrics(metrics: dict) -> None:
    """Display inference metrics."""

    print("\n--- Inference Metrics ---")
    print(f"Total client time: {metrics['client_time']:.2f} seconds")
    print(f"Model loading: {metrics['load_time']:.3f} seconds")
    print(f"Prompt evaluation: {metrics['prompt_time']:.3f} seconds")
    print(f"Token generation: {metrics['generation_time']:.3f} seconds")
    print(f"Prompt tokens: {metrics['prompt_tokens']}")
    print(f"Generated tokens: {metrics['generated_tokens']}")
    print(f"Generation speed: {metrics['tokens_per_second']:.2f} tokens/sec")
    print(f"Completion reason: {metrics['completion_reason']}")
