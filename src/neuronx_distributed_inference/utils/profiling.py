"""
Lightweight profiling utility for measuring module-level latencies in NeuronX Distributed Inference.

This module provides minimal-overhead timing utilities to measure execution time
of different components in the inference pipeline.
"""

import time
import threading
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from contextlib import contextmanager
import os


@dataclass
class TimingRecord:
    """Single timing record for a module execution."""
    module_name: str
    layer_idx: Optional[int]
    execution_time_ms: float
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProfilingData:
    """Container for all profiling data collected during inference."""
    timings: List[TimingRecord] = field(default_factory=list)
    total_inference_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_timing(self, module_name: str, execution_time_ms: float, 
                   layer_idx: Optional[int] = None, metadata: Optional[Dict[str, Any]] = None):
        """Add a timing record to the profiling data."""
        self.timings.append(TimingRecord(
            module_name=module_name,
            layer_idx=layer_idx,
            execution_time_ms=execution_time_ms,
            timestamp=time.time(),
            metadata=metadata or {}
        ))
    
    def get_module_timings(self, module_name: str) -> List[TimingRecord]:
        """Get all timing records for a specific module."""
        return [t for t in self.timings if t.module_name == module_name]
    
    def get_layer_timings(self, layer_idx: int) -> List[TimingRecord]:
        """Get all timing records for a specific layer."""
        return [t for t in self.timings if t.layer_idx == layer_idx]
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary statistics of all timings."""
        summary = {}
        module_totals = {}
        
        for timing in self.timings:
            module = timing.module_name
            if module not in module_totals:
                module_totals[module] = 0.0
            module_totals[module] += timing.execution_time_ms
        
        summary.update(module_totals)
        summary['total_inference_time'] = self.total_inference_time_ms
        return summary
    
    def print_summary(self):
        """Print a formatted summary of profiling data."""
        summary = self.get_summary()
        print("\n=== Profiling Summary ===")
        print(f"Total inference time: {summary.get('total_inference_time', 0):.2f} ms")
        
        # Sort modules by total time
        module_times = {k: v for k, v in summary.items() if k != 'total_inference_time'}
        sorted_modules = sorted(module_times.items(), key=lambda x: x[1], reverse=True)
        
        print("\nModule timings:")
        for module_name, total_time in sorted_modules:
            print(f"  {module_name}: {total_time:.2f} ms")
        
        print("=" * 30)


class Profiler:
    """Thread-safe profiler for measuring module execution times."""
    
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._local = threading.local()
        self._data = ProfilingData()
        self._lock = threading.Lock()
    
    def is_enabled(self) -> bool:
        """Check if profiling is enabled."""
        return self.enabled
    
    def enable(self):
        """Enable profiling."""
        self.enabled = True
    
    def disable(self):
        """Disable profiling."""
        self.enabled = False
    
    def get_data(self) -> ProfilingData:
        """Get current profiling data."""
        with self._lock:
            return self._data
    
    def clear_data(self):
        """Clear all profiling data."""
        with self._lock:
            self._data = ProfilingData()
    
    @contextmanager
    def time_module(self, module_name: str, layer_idx: Optional[int] = None, 
                   metadata: Optional[Dict[str, Any]] = None):
        """Context manager for timing module execution."""
        if not self.enabled:
            yield
            return
        
        # Debug: Print when timing starts
        print(f"[PROFILING] Starting timing for {module_name} (layer {layer_idx})")
        
        start_time = time.perf_counter()
        try:
            yield
        finally:
            end_time = time.perf_counter()
            execution_time_ms = (end_time - start_time) * 1000.0
            
            # Debug: Print timing result
            print(f"[PROFILING] Completed timing for {module_name} (layer {layer_idx}): {execution_time_ms:.2f} ms")
            
            with self._lock:
                self._data.add_timing(
                    module_name=module_name,
                    layer_idx=layer_idx,
                    execution_time_ms=execution_time_ms,
                    metadata=metadata
                )
    
    def time_function(self, module_name: str, layer_idx: Optional[int] = None, 
                     metadata: Optional[Dict[str, Any]] = None):
        """Decorator for timing function execution."""
        def decorator(func):
            def wrapper(*args, **kwargs):
                if not self.enabled:
                    return func(*args, **kwargs)
                
                with self.time_module(module_name, layer_idx, metadata):
                    return func(*args, **kwargs)
            return wrapper
        return decorator


# Global profiler instance
_global_profiler = Profiler()


def get_profiler() -> Profiler:
    """Get the global profiler instance."""
    return _global_profiler


def is_profiling_enabled() -> bool:
    """Check if global profiling is enabled."""
    return _global_profiler.is_enabled()


def enable_profiling():
    """Enable global profiling."""
    _global_profiler.enable()


def disable_profiling():
    """Disable global profiling."""
    _global_profiler.disable()


def get_profiling_data() -> ProfilingData:
    """Get current profiling data."""
    return _global_profiler.get_data()


def clear_profiling_data():
    """Clear all profiling data."""
    _global_profiler.clear_data()


@contextmanager
def time_module(module_name: str, layer_idx: Optional[int] = None, 
               metadata: Optional[Dict[str, Any]] = None):
    """Context manager for timing module execution using global profiler."""
    with _global_profiler.time_module(module_name, layer_idx, metadata):
        yield


def time_function(module_name: str, layer_idx: Optional[int] = None, 
                 metadata: Optional[Dict[str, Any]] = None):
    """Decorator for timing function execution using global profiler."""
    return _global_profiler.time_function(module_name, layer_idx, metadata)


def initialize_profiling_from_env():
    """Initialize profiling settings from environment variables."""
    # Check for NXD_PROFILING_ENABLED environment variable
    profiling_enabled = os.getenv('NXD_PROFILING_ENABLED', 'false').lower() in ('true', '1', 'yes')
    
    if profiling_enabled:
        enable_profiling()
        print("NXD Profiling enabled via environment variable")
    else:
        disable_profiling()


def initialize_profiling_from_config(config):
    """Initialize profiling settings from NeuronConfig."""
    if hasattr(config, 'neuron_config') and hasattr(config.neuron_config, 'profiling_enabled'):
        if config.neuron_config.profiling_enabled:
            enable_profiling()
            print("NXD Profiling enabled via config")
        else:
            disable_profiling()
    else:
        # Fallback to environment variable if config doesn't have profiling settings
        initialize_profiling_from_env()


# Initialize profiling from environment on module import
initialize_profiling_from_env()
