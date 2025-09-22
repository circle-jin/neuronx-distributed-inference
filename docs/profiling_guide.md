# NeuronX Distributed Inference Profiling Guide

This guide explains how to use the profiling functionality in NeuronX Distributed Inference to measure module-level latencies in Qwen3 MoE models.

## Overview

The profiling system provides detailed timing information for different components of the inference pipeline, helping you identify performance bottlenecks and optimize your model's performance.

## Features

- **Module-level timing**: Measure execution time for individual modules (attention, MoE, norm layers, etc.)
- **Layer-level breakdown**: Get timing data for each layer in the model
- **Minimal overhead**: Designed to have ≤3% performance impact when enabled
- **Flexible control**: Enable/disable via environment variables or config
- **Rich metadata**: Include additional context with timing measurements

## Quick Start

### 1. Enable Profiling

#### Method 1: Environment Variable
```bash
export NXD_PROFILING_ENABLED=true
```

#### Method 2: Programmatically
```python
from neuronx_distributed_inference.utils.profiling import enable_profiling
enable_profiling()
```

#### Method 3: Config
```python
neuron_config = MoENeuronConfig(
    # ... other config options ...
    profiling_enabled=True,
    profiling_include_metadata=True
)
```

### 2. Run Inference

```python
from neuronx_distributed_inference.models.qwen3_moe.modeling_qwen3_moe import NeuronQwen3MoeForCausalLM
from neuronx_distributed_inference.utils.hf_adapter import HuggingFaceGenerationAdapter

# Load model
model = NeuronQwen3MoeForCausalLM(traced_model_path)
model.load(traced_model_path)

# Run inference
generation_model = HuggingFaceGenerationAdapter(model)
outputs = generation_model.generate(input_ids, max_length=100)

# Check if profiling data is available
if hasattr(outputs, 'profiling_data') and outputs.profiling_data:
    outputs.print_profiling_summary()
```

### 3. Analyze Results

```python
# Get profiling summary
summary = outputs.get_profiling_summary()
print(f"Total inference time: {summary['total_inference_time']:.2f} ms")

# Get module-specific timings
attention_timings = outputs.get_module_timings("attention_forward")
for timing in attention_timings:
    print(f"Layer {timing['layer_idx']}: {timing['execution_time_ms']:.2f} ms")

# Get layer-specific timings
layer_0_timings = outputs.get_layer_timings(0)
for timing in layer_0_timings:
    print(f"{timing['module_name']}: {timing['execution_time_ms']:.2f} ms")
```

## Detailed Usage

### Profiling Data Structure

The profiling system collects the following information:

- **Module name**: Identifier for the component being measured
- **Layer index**: Which layer the measurement was taken from
- **Execution time**: Time in milliseconds
- **Timestamp**: When the measurement was taken
- **Metadata**: Additional context (e.g., attention type, context encoding mode)

### Available Modules

The following modules are profiled:

- `embedding`: Input token embedding
- `input_layernorm`: Input layer normalization
- `attention_forward`: Attention computation
- `qkv_computation`: Query, Key, Value projection
- `attention_computation`: Core attention mechanism
- `output_projection`: Output projection layer
- `post_attention_norm`: Post-attention layer normalization
- `moe_mlp`: MoE (Mixture of Experts) MLP computation
- `final_norm`: Final layer normalization
- `decoder_layer_X`: Complete decoder layer execution (where X is the layer index)

### Performance Impact

The profiling system is designed to have minimal performance impact:

- **Disabled**: No overhead
- **Enabled**: ≤3% performance impact
- **Thread-safe**: Safe for multi-threaded environments

### Advanced Configuration

#### Custom Profiling

You can add custom profiling points in your code:

```python
from neuronx_distributed_inference.utils.profiling import time_module

# Profile a custom function
with time_module("custom_operation", layer_idx=0, metadata={"custom": "data"}):
    # Your custom code here
    result = expensive_operation()
```

#### Profiling Decorator

```python
from neuronx_distributed_inference.utils.profiling import time_function

@time_function("my_function", layer_idx=0)
def my_function():
    # Function implementation
    pass
```

## Example Output

```
=== Profiling Summary ===
Total inference time: 1250.45 ms

Module timings:
  decoder_layer_0: 45.23 ms
  decoder_layer_1: 44.87 ms
  decoder_layer_2: 45.12 ms
  ...
  attention_forward: 320.15 ms
  moe_mlp: 280.33 ms
  qkv_computation: 150.22 ms
  embedding: 12.45 ms
  final_norm: 8.90 ms
==============================
```

## Troubleshooting

### Profiling Not Working

1. **Check if profiling is enabled**:
   ```python
   from neuronx_distributed_inference.utils.profiling import is_profiling_enabled
   print(f"Profiling enabled: {is_profiling_enabled()}")
   ```

2. **Verify environment variable**:
   ```bash
   echo $NXD_PROFILING_ENABLED
   ```

3. **Check config settings**:
   ```python
   print(f"Config profiling enabled: {config.neuron_config.profiling_enabled}")
   ```

### High Overhead

If profiling overhead exceeds 3%:

1. **Reduce metadata collection**:
   ```python
   neuron_config.profiling_include_metadata = False
   ```

2. **Profile only specific modules**:
   ```python
   # Disable profiling for less critical modules
   # (This requires code modification)
   ```

### Memory Issues

If you encounter memory issues with profiling:

1. **Clear profiling data regularly**:
   ```python
   from neuronx_distributed_inference.utils.profiling import clear_profiling_data
   clear_profiling_data()
   ```

2. **Limit profiling scope**:
   ```python
   # Profile only during development/testing
   if os.getenv('NXD_PROFILING_ENABLED') == 'true':
       # Enable profiling
   ```

## Best Practices

1. **Use profiling during development**: Enable profiling when optimizing your model, disable in production
2. **Profile representative workloads**: Use realistic input sizes and sequences
3. **Monitor overhead**: Regularly check that profiling overhead stays within acceptable limits
4. **Clear data between runs**: Clear profiling data between different inference runs for accurate measurements
5. **Analyze trends**: Look for patterns across multiple runs rather than single measurements

## API Reference

### Core Functions

- `enable_profiling()`: Enable global profiling
- `disable_profiling()`: Disable global profiling
- `is_profiling_enabled()`: Check if profiling is enabled
- `get_profiling_data()`: Get current profiling data
- `clear_profiling_data()`: Clear all profiling data

### Context Managers

- `time_module(name, layer_idx=None, metadata=None)`: Time a code block
- `time_function(name, layer_idx=None, metadata=None)`: Decorator for timing functions

### Data Classes

- `ProfilingData`: Container for all profiling measurements
- `TimingRecord`: Individual timing measurement
- `ProfilingCausalLMOutputWithPast`: Extended output with profiling data

## Examples

See the following example files:

- `examples/profiling_qwen3_moe_demo.py`: Complete profiling demonstration
- `test/unit/utils/test_profiling.py`: Unit tests for profiling functionality

## Support

For issues or questions about profiling:

1. Check the troubleshooting section above
2. Review the example code
3. Run the unit tests to verify functionality
4. Contact the NeuronX Distributed Inference team

