"""
Redis Cache Module - Production-Grade Caching Layer

This module provides Redis-backed caching for:
- Query responses (full pipeline cache)
- Embeddings (avoid recomputation)
- LLM responses (reduce API costs)

Design Principles:
- Graceful fallback to in-memory when Redis unavailable
- TTL-based expiration
- Automatic serialization/deserialization
- Thread-safe operations
"""

from __future__ import annotations

import hashlib
import json
import pickle
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import wraps
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Generic,
    List,
    Optional,
    TypeVar,
    Union,
)

import yaml

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

T = TypeVar("T")


@dataclass
class CacheEntry(Generic[T]):
    """
    Cache entry with metadata.
    
    Attributes:
        value: Cached value
        created_at: Timestamp of creation
        ttl: Time-to-live in seconds
        hits: Number of cache hits
    """
    value: T
    created_at: float = field(default_factory=time.time)
    ttl: Optional[int] = None
    hits: int = 0
    
    @property
    def is_expired(self) -> bool:
        """Check if entry is expired."""
        if self.ttl is None:
            return False
        return time.time() - self.created_at > self.ttl


class CacheBackend(ABC):
    """Abstract base class for cache backends."""
    
    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        ...
    
    @abstractmethod
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache."""
        ...
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete value from cache."""
        ...
    
    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        ...
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all entries."""
        ...
    
    @abstractmethod
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        ...


class InMemoryCache(CacheBackend):
    """
    Thread-safe in-memory cache with TTL support.
    
    Used as fallback when Redis is unavailable.
    """
    
    def __init__(self, max_size: int = 10000):
        """
        Initialize in-memory cache.
        
        Args:
            max_size: Maximum number of entries
        """
        self.max_size = max_size
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        with self._lock:
            entry = self._cache.get(key)
            
            if entry is None:
                self._misses += 1
                return None
            
            if entry.is_expired:
                del self._cache[key]
                self._misses += 1
                return None
            
            entry.hits += 1
            self._hits += 1
            return entry.value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache."""
        with self._lock:
            # Evict if at capacity
            if len(self._cache) >= self.max_size:
                self._evict_lru()
            
            self._cache[key] = CacheEntry(value=value, ttl=ttl)
            return True
    
    def delete(self, key: str) -> bool:
        """Delete value from cache."""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return False
            if entry.is_expired:
                del self._cache[key]
                return False
            return True
    
    def clear(self) -> None:
        """Clear all entries."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0
    
    def _evict_lru(self) -> None:
        """Evict least recently used entries."""
        # Remove expired first
        expired = [k for k, v in self._cache.items() if v.is_expired]
        for k in expired:
            del self._cache[k]
        
        # If still over capacity, remove oldest
        if len(self._cache) >= self.max_size:
            oldest = min(self._cache.items(), key=lambda x: x[1].created_at)
            del self._cache[oldest[0]]
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            total = self._hits + self._misses
            return {
                "backend": "memory",
                "size": len(self._cache),
                "max_size": self.max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total > 0 else 0.0
            }


class RedisCache(CacheBackend):
    """
    Redis-backed cache with automatic serialization.
    
    Features:
    - Connection pooling
    - Automatic reconnection
    - Pickle serialization for complex types
    - JSON serialization for simple types
    """
    
    _instance: ClassVar[Optional["RedisCache"]] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()
    
    def __new__(
        cls,
        redis_url: str = "redis://localhost:6379/0",
        prefix: str = "rag:",
        default_ttl: int = 3600
    ) -> "RedisCache":
        """Thread-safe singleton."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._redis_url = redis_url
                    instance._prefix = prefix
                    instance._default_ttl = default_ttl
                    instance._client = None
                    instance._connected = False
                    instance._hits = 0
                    instance._misses = 0
                    cls._instance = instance
        return cls._instance
    
    def _ensure_connected(self) -> bool:
        """Ensure Redis connection is established."""
        if self._connected and self._client is not None:
            try:
                self._client.ping()
                return True
            except Exception:
                self._connected = False
        
        try:
            import redis
            
            self._client = redis.from_url(
                self._redis_url,
                decode_responses=False,  # We handle encoding
                socket_timeout=5,
                socket_connect_timeout=5
            )
            self._client.ping()
            self._connected = True
            logger.info(f"Connected to Redis: {self._redis_url}")
            return True
            
        except ImportError:
            logger.warning("redis package not installed")
            return False
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}")
            self._connected = False
            return False
    
    def _make_key(self, key: str) -> str:
        """Create prefixed key."""
        return f"{self._prefix}{key}"
    
    def _serialize(self, value: Any) -> bytes:
        """Serialize value for storage."""
        try:
            # Try JSON first for simple types
            return json.dumps(value).encode("utf-8")
        except (TypeError, ValueError):
            # Fall back to pickle for complex types
            return pickle.dumps(value)
    
    def _deserialize(self, data: bytes) -> Any:
        """Deserialize stored value."""
        try:
            return json.loads(data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return pickle.loads(data)
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        if not self._ensure_connected():
            return None
        
        try:
            data = self._client.get(self._make_key(key))
            
            if data is None:
                self._misses += 1
                return None
            
            self._hits += 1
            return self._deserialize(data)
            
        except Exception as e:
            logger.error(f"Redis get failed: {e}")
            return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache."""
        if not self._ensure_connected():
            return False
        
        try:
            ttl = ttl or self._default_ttl
            data = self._serialize(value)
            
            self._client.setex(
                self._make_key(key),
                ttl,
                data
            )
            return True
            
        except Exception as e:
            logger.error(f"Redis set failed: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """Delete value from cache."""
        if not self._ensure_connected():
            return False
        
        try:
            return bool(self._client.delete(self._make_key(key)))
        except Exception as e:
            logger.error(f"Redis delete failed: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        if not self._ensure_connected():
            return False
        
        try:
            return bool(self._client.exists(self._make_key(key)))
        except Exception:
            return False
    
    def clear(self) -> None:
        """Clear all entries with our prefix."""
        if not self._ensure_connected():
            return
        
        try:
            pattern = f"{self._prefix}*"
            cursor = 0
            while True:
                cursor, keys = self._client.scan(cursor, match=pattern, count=100)
                if keys:
                    self._client.delete(*keys)
                if cursor == 0:
                    break
            
            self._hits = 0
            self._misses = 0
            
        except Exception as e:
            logger.error(f"Redis clear failed: {e}")
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self._hits + self._misses
        return {
            "backend": "redis",
            "connected": self._connected,
            "url": self._redis_url,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0.0
        }


class CacheManager:
    """
    Unified cache manager with fallback support.
    
    Uses Redis if available, falls back to in-memory cache.
    
    Usage:
        cache = CacheManager()
        
        # Cache operations
        cache.set("key", value, ttl=3600)
        value = cache.get("key")
        
        # Decorator usage
        @cache.cached(ttl=3600)
        def expensive_function(arg):
            ...
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        prefer_redis: bool = True
    ):
        """
        Initialize cache manager.
        
        Args:
            config_path: Path to configuration
            prefer_redis: Try Redis first
        """
        self._load_config(config_path)
        
        # Initialize backends
        self._memory_cache = InMemoryCache(
            max_size=self.config.get("cache", {}).get("memory_max_size", 10000)
        )
        
        self._redis_cache: Optional[RedisCache] = None
        if prefer_redis:
            redis_url = self.config.get("cache", {}).get(
                "redis_url", "redis://localhost:6379/0"
            )
            try:
                self._redis_cache = RedisCache(
                    redis_url=redis_url,
                    prefix=self.config.get("cache", {}).get("prefix", "rag:"),
                    default_ttl=self.config.get("cache", {}).get("ttl", 3600)
                )
            except Exception as e:
                logger.warning(f"Redis initialization failed: {e}")
        
        self._primary = self._get_primary_backend()
        logger.info(f"CacheManager initialized (primary={self._primary.stats()['backend']})")
    
    def _load_config(self, config_path: str) -> None:
        """Load configuration."""
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        except FileNotFoundError:
            self.config = {}
    
    def _get_primary_backend(self) -> CacheBackend:
        """Determine primary cache backend."""
        if self._redis_cache and self._redis_cache._ensure_connected():
            return self._redis_cache
        return self._memory_cache
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        return self._primary.get(key)
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache."""
        return self._primary.set(key, value, ttl)
    
    def delete(self, key: str) -> bool:
        """Delete value from cache."""
        return self._primary.delete(key)
    
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        return self._primary.exists(key)
    
    def clear(self) -> None:
        """Clear all caches."""
        self._memory_cache.clear()
        if self._redis_cache:
            self._redis_cache.clear()
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        stats = {
            "primary": self._primary.stats(),
            "memory": self._memory_cache.stats()
        }
        if self._redis_cache:
            stats["redis"] = self._redis_cache.stats()
        return stats
    
    def cached(
        self,
        ttl: Optional[int] = None,
        key_prefix: str = "",
        key_fn: Optional[Callable[..., str]] = None
    ):
        """
        Decorator for caching function results.
        
        Args:
            ttl: Time-to-live in seconds
            key_prefix: Prefix for cache key
            key_fn: Custom function to generate cache key
        """
        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args, **kwargs):
                # Generate cache key
                if key_fn:
                    key = key_fn(*args, **kwargs)
                else:
                    key = self._generate_key(func, args, kwargs)
                
                if key_prefix:
                    key = f"{key_prefix}:{key}"
                
                # Try cache
                cached = self.get(key)
                if cached is not None:
                    return cached
                
                # Compute and cache
                result = func(*args, **kwargs)
                self.set(key, result, ttl)
                
                return result
            
            return wrapper
        return decorator
    
    def _generate_key(
        self,
        func: Callable,
        args: tuple,
        kwargs: dict
    ) -> str:
        """Generate cache key from function and arguments."""
        parts = [func.__module__, func.__name__]
        
        # Add args
        for arg in args:
            parts.append(str(arg)[:100])  # Limit length
        
        # Add kwargs
        for k, v in sorted(kwargs.items()):
            parts.append(f"{k}={str(v)[:100]}")
        
        key_str = "|".join(parts)
        return hashlib.md5(key_str.encode()).hexdigest()


# Global cache instance
_cache_manager: Optional[CacheManager] = None


def get_cache_manager(config_path: str = "config/config.yaml") -> CacheManager:
    """Get or create global cache manager."""
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = CacheManager(config_path)
    return _cache_manager


# Convenience decorators
def cached(ttl: int = 3600, prefix: str = ""):
    """Simple caching decorator."""
    def decorator(func: Callable) -> Callable:
        cache = get_cache_manager()
        return cache.cached(ttl=ttl, key_prefix=prefix)(func)
    return decorator
