"""
Extended output classes that include profiling data for NeuronX Distributed Inference.
"""

from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from neuronx_distributed_inference.utils.profiling import ProfilingData


@dataclass
class ProfilingCausalLMOutputWithPast(CausalLMOutputWithPast):
    """
    Extended CausalLMOutputWithPast that includes profiling data.
    
    This class extends the standard HuggingFace CausalLMOutputWithPast to include
    detailed profiling information about module execution times.
    """
    
    profiling_data: Optional[ProfilingData] = None
    tokens: Optional[torch.LongTensor] = None  # ← tokens 속성 추가
    
    def get_profiling_summary(self) -> Dict[str, float]:
        """Get a summary of profiling data."""
        if self.profiling_data is None:
            return {}
        return self.profiling_data.get_summary()
    
    def get_module_timings(self, module_name: str) -> List[Dict[str, Any]]:
        """Get timing records for a specific module."""
        if self.profiling_data is None:
            return []
        
        timings = self.profiling_data.get_module_timings(module_name)
        return [
            {
                "module_name": t.module_name,
                "layer_idx": t.layer_idx,
                "execution_time_ms": t.execution_time_ms,
                "timestamp": t.timestamp,
                "metadata": t.metadata
            }
            for t in timings
        ]
    
    def get_layer_timings(self, layer_idx: int) -> List[Dict[str, Any]]:
        """Get timing records for a specific layer."""
        if self.profiling_data is None:
            return []
        
        timings = self.profiling_data.get_layer_timings(layer_idx)
        return [
            {
                "module_name": t.module_name,
                "layer_idx": t.layer_idx,
                "execution_time_ms": t.execution_time_ms,
                "timestamp": t.timestamp,
                "metadata": t.metadata
            }
            for t in timings
        ]
    
    def print_profiling_summary(self):
        """Print a formatted summary of profiling data."""
        if self.profiling_data is None:
            print("No profiling data available")
            return
        
        summary = self.get_profiling_summary()
        print("\n=== Profiling Summary ===")
        print(f"Total inference time: {summary.get('total_inference_time', 0):.2f} ms")
        
        # Sort modules by total time
        module_times = {k: v for k, v in summary.items() if k != 'total_inference_time'}
        sorted_modules = sorted(module_times.items(), key=lambda x: x[1], reverse=True)
        
        print("\nModule timings:")
        for module_name, total_time in sorted_modules:
            print(f"  {module_name}: {total_time:.2f} ms")
        
        print("=" * 30)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary including profiling data."""
        base_dict = super().to_dict()
        if self.profiling_data is not None:
            base_dict["profiling_data"] = {
                "timings": [
                    {
                        "module_name": t.module_name,
                        "layer_idx": t.layer_idx,
                        "execution_time_ms": t.execution_time_ms,
                        "timestamp": t.timestamp,
                        "metadata": t.metadata
                    }
                    for t in self.profiling_data.timings
                ],
                "total_inference_time_ms": self.profiling_data.total_inference_time_ms,
                "metadata": self.profiling_data.metadata
            }
        return base_dict


def create_profiling_output(base_output: CausalLMOutputWithPast, 
                          profiling_data: Optional[ProfilingData] = None) -> ProfilingCausalLMOutputWithPast:
    """
    Create a ProfilingCausalLMOutputWithPast from a base CausalLMOutputWithPast.
    
    Args:
        base_output: The base CausalLMOutputWithPast output
        profiling_data: Optional profiling data to include
        
    Returns:
        ProfilingCausalLMOutputWithPast with profiling data
    """
    # Create the new profiling output object with all base attributes
    profiling_output = ProfilingCausalLMOutputWithPast(
        logits=base_output.logits,
        past_key_values=base_output.past_key_values,
        hidden_states=base_output.hidden_states,
        attentions=base_output.attentions,
        profiling_data=profiling_data
    )
    
    # Copy all dynamic attributes from base_output to profiling_output
    # This includes 'tokens' and any other attributes that might be dynamically added
    for attr_name in dir(base_output):
        if (not attr_name.startswith('_') and 
            attr_name not in ['logits', 'past_key_values', 'hidden_states', 'attentions']):
            try:
                attr_value = getattr(base_output, attr_name)
                if not callable(attr_value):  # Only copy non-callable attributes
                    setattr(profiling_output, attr_name, attr_value)
            except (AttributeError, TypeError):
                # Skip attributes that can't be copied
                continue
    
    return profiling_output
