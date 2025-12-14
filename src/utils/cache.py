import functools
import hashlib
from typing import Any, Optional
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Cache:
    def __init__(self):
        # In-memory cache for demonstration. 
        # For production, use Redis or DiskCache.
        self._cache = {}

    def get(self, key: str) -> Optional[Any]:
        return self._cache.get(key)
        
    def set(self, key: str, value: Any):
        self._cache[key] = value

    def clear(self):
        self._cache.clear()

# Global instance
_global_cache = Cache()

def cached(func):
    """Simple in-memory caching decorator."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Create a key based on args
        # This is a naive implementation
        key_parts = [func.__name__]
        key_parts.extend([str(a) for a in args])
        key_parts.extend([f"{k}={v}" for k, v in sorted(kwargs.items())])
        
        key_str = "|".join(key_parts)
        key_hash = hashlib.md5(key_str.encode()).hexdigest()
        
        cached_val = _global_cache.get(key_hash)
        if cached_val is not None:
            logger.debug(f"Cache hit for {func.__name__}")
            return cached_val
            
        result = func(*args, **kwargs)
        _global_cache.set(key_hash, result)
        return result
    return wrapper
