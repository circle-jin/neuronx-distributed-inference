"""
Example demonstrating how to use profiling with Qwen3 MoE model.

This example shows how to:
1. Enable profiling via environment variable or config
2. Run inference with profiling enabled
3. Access and analyze profiling data
"""

import os
import torch

from transformers import AutoTokenizer, GenerationConfig

from neuronx_distributed_inference.models.config import MoENeuronConfig, OnDeviceSamplingConfig
from neuronx_distributed_inference.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeInferenceConfig, NeuronQwen3MoeForCausalLM
from neuronx_distributed_inference.utils.hf_adapter import HuggingFaceGenerationAdapter, load_pretrained_config
from neuronx_distributed_inference.models.profiling_output import ProfilingCausalLMOutputWithPast
from neuronx_distributed_inference.utils.profiling import enable_profiling, get_profiling_data, clear_profiling_data, is_profiling_enabled

# Set up paths
model_path = "/home/ubuntu/xpu/model_hf/Qwen3-30B-A3B"
traced_model_path = "/home/ubuntu/xpu/traced_model/Qwen3-30B-A3B"

torch.manual_seed(0)


def run_profiling_demo():
    """Run the profiling demo."""
    
    print("=== Qwen3 MoE Profiling Demo ===\n")
    
    # Method 1: Enable profiling via environment variable
    print("1. Enabling profiling via environment variable...")
    os.environ['NXD_PROFILING_ENABLED'] = 'true'
    
    # Method 2: Enable profiling programmatically
    print("2. Enabling profiling programmatically...")
    enable_profiling()
    
    # Clear any existing profiling data
    clear_profiling_data()
    
    # Initialize configs and tokenizer
    generation_config = GenerationConfig.from_pretrained(model_path)
    
    # Create neuron config with profiling enabled
    neuron_config = MoENeuronConfig(
        tp_degree=8,
        batch_size=1,
        max_context_length=128,
        seq_len=1024,
        on_device_sampling_config=OnDeviceSamplingConfig(do_sample=True, temperature=0.6, top_k=20, top_p=0.95),
        enable_bucketing=False,
        flash_decoding_enabled=False,
        # Enable profiling via config
        profiling_enabled=True,
        profiling_include_metadata=True
    )
    
    config = Qwen3MoeInferenceConfig(
        neuron_config,
        load_config=load_pretrained_config(model_path),
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right")
    tokenizer.pad_token = tokenizer.eos_token
    
    print("3. Loading model from compiled checkpoint...")
    model = NeuronQwen3MoeForCausalLM(traced_model_path, config)
    model.load(traced_model_path)
    
    # Debug: Check if profiling is still enabled after model loading
    print(f"   Profiling enabled after model loading: {is_profiling_enabled()}")
    profiling_data_before = get_profiling_data()
    print(f"   Profiling data before inference: {len(profiling_data_before.timings) if profiling_data_before else 0} records")
    
    # Generate outputs with profiling
    print("4. Running inference with profiling...")
    prompt = "Give me a short introduction to large language models."
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )
    inputs = tokenizer([text], padding=True, return_tensors="pt")
    
    generation_model = HuggingFaceGenerationAdapter(model)
    
    # Run inference
    print(f"   Profiling enabled before generation: {is_profiling_enabled()}")
    outputs = generation_model.generate(
        inputs.input_ids,
        generation_config=generation_config,
        attention_mask=inputs.attention_mask,
        max_length=model.config.neuron_config.max_length,
    )
    
    # Debug: Check profiling data immediately after generation
    profiling_data_after = get_profiling_data()
    print(f"   Profiling data after generation: {len(profiling_data_after.timings) if profiling_data_after else 0} records")
    if profiling_data_after and profiling_data_after.timings:
        print(f"   First few timing records:")
        for i, timing in enumerate(profiling_data_after.timings[:5]):
            print(f"     {i+1}. {timing.module_name} (layer {timing.layer_idx}): {timing.execution_time_ms:.2f} ms")
    
    # Decode outputs
    output_tokens = tokenizer.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    print("Generated outputs:")
    for i, output_token in enumerate(output_tokens):
        print(f"Output {i}: {output_token}")
    
    # Analyze profiling data
    print("\n5. Analyzing profiling data...")
    
    # Get profiling data from global profiler
    profiling_data = get_profiling_data()
    
    if profiling_data and profiling_data.timings:
        print(f"\nTotal inference time: {profiling_data.total_inference_time_ms:.2f} ms")
        print(f"Number of timing records: {len(profiling_data.timings)}")
        
        # Print summary
        profiling_data.print_summary()
        
        # Analyze by module type
        print("\n6. Detailed analysis by module type:")
        module_summary = {}
        for timing in profiling_data.timings:
            module = timing.module_name
            if module not in module_summary:
                module_summary[module] = {
                    'total_time': 0.0,
                    'count': 0,
                    'layers': set()
                }
            module_summary[module]['total_time'] += timing.execution_time_ms
            module_summary[module]['count'] += 1
            if timing.layer_idx is not None:
                module_summary[module]['layers'].add(timing.layer_idx)
        
        for module, stats in module_summary.items():
            avg_time = stats['total_time'] / stats['count']
            layers_str = f" (layers: {sorted(stats['layers'])})" if stats['layers'] else ""
            print(f"  {module}: {stats['total_time']:.2f} ms total, {avg_time:.2f} ms avg, {stats['count']} calls{layers_str}")
        
        # Analyze by layer
        print("\n7. Analysis by layer:")
        layer_summary = {}
        for timing in profiling_data.timings:
            if timing.layer_idx is not None:
                layer = timing.layer_idx
                if layer not in layer_summary:
                    layer_summary[layer] = {'total_time': 0.0, 'modules': set()}
                layer_summary[layer]['total_time'] += timing.execution_time_ms
                layer_summary[layer]['modules'].add(timing.module_name)
        
        for layer in sorted(layer_summary.keys()):
            stats = layer_summary[layer]
            modules_str = ", ".join(sorted(stats['modules']))
            print(f"  Layer {layer}: {stats['total_time']:.2f} ms ({modules_str})")
        
        # Find bottlenecks
        print("\n8. Performance bottlenecks:")
        total_time = profiling_data.total_inference_time_ms
        for timing in profiling_data.timings:
            percentage = (timing.execution_time_ms / total_time) * 100
            if percentage > 5.0:  # More than 5% of total time
                layer_info = f" (layer {timing.layer_idx})" if timing.layer_idx is not None else ""
                print(f"  {timing.module_name}{layer_info}: {timing.execution_time_ms:.2f} ms ({percentage:.1f}%)")
    
    else:
        print("No profiling data available. Make sure profiling is enabled.")
    
    print("\n=== Profiling Demo Complete ===")


def run_profiling_comparison():
    """Run a comparison between profiling enabled and disabled."""
    
    print("\n=== Profiling Performance Comparison ===\n")
    
    # Test with profiling disabled
    print("1. Running inference with profiling DISABLED...")
    os.environ['NXD_PROFILING_ENABLED'] = 'false'
    clear_profiling_data()
    
    # Load model using global variables (already compiled model)
    model = NeuronQwen3MoeForCausalLM(traced_model_path)
    model.load(traced_model_path)
    tokenizer = AutoTokenizer.from_pretrained(traced_model_path)
    
    # Simple inference
    prompt = "Hello, how are you?"
    inputs = tokenizer([prompt], return_tensors="pt")
    
    import time
    start_time = time.perf_counter()
    
    generation_model = HuggingFaceGenerationAdapter(model)
    outputs = generation_model.generate(
        inputs.input_ids,
        max_length=50,
        do_sample=False
    )
    
    end_time = time.perf_counter()
    disabled_time = (end_time - start_time) * 1000.0
    
    print(f"Time with profiling disabled: {disabled_time:.2f} ms")
    
    # Test with profiling enabled
    print("\n2. Running inference with profiling ENABLED...")
    os.environ['NXD_PROFILING_ENABLED'] = 'true'
    enable_profiling()
    clear_profiling_data()
    
    start_time = time.perf_counter()
    
    outputs = generation_model.generate(
        inputs.input_ids,
        max_length=50,
        do_sample=False
    )
    
    end_time = time.perf_counter()
    enabled_time = (end_time - start_time) * 1000.0
    
    print(f"Time with profiling enabled: {enabled_time:.2f} ms")
    
    # Calculate overhead
    overhead = ((enabled_time - disabled_time) / disabled_time) * 100
    print(f"\nProfiling overhead: {overhead:.2f}%")
    
    if overhead <= 3.0:
        print("✅ Profiling overhead is within acceptable limits (≤3%)")
    else:
        print("⚠️  Profiling overhead exceeds 3% threshold")
    
    # Show profiling data
    profiling_data = get_profiling_data()
    if profiling_data and profiling_data.timings:
        print(f"\nProfiling data collected: {len(profiling_data.timings)} timing records")
        profiling_data.print_summary()


if __name__ == "__main__":
    # Run the main profiling demo
    run_profiling_demo()
    
    # Run performance comparison
    # run_profiling_comparison()
