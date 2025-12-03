"""
Evaluation Cache Implementation.

This module provides a caching mechanism for evaluation results with TTL support.
"""
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple
import threading

class EvaluationCache:
    """
    Thread-safe LRU cache with Time-To-Live (TTL) support.
    """
    
    def __init__(self, max_size: int = 1000, ttl: int = 300):
        """
        Initialize the cache.
        
        Args:
            max_size: Maximum number of items to store.
            ttl: Time-to-live in seconds.
        """
        self.max_size = max_size
        self.ttl = ttl
        self._cache: OrderedDict[str, Tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get an item from the cache.
        
        Args:
            key: Cache key.
            
        Returns:
            Cached value if found and not expired, else None.
        """
        with self._lock:
            if key not in self._cache:
                return None
            
            timestamp, value = self._cache[key]
            
            # Check expiration
            if time.time() - timestamp > self.ttl:
                del self._cache[key]
                return None
            
            # Move to end (LRU)
            self._cache.move_to_end(key)
            return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set an item in the cache.
        
        Args:
            key: Cache key.
            value: Value to cache.
        """
        with self._lock:
            # Remove if exists to update position
            if key in self._cache:
                del self._cache[key]
            
            # Evict if full
            if len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)
            
            self._cache[key] = (time.time(), value)
    
    def clear(self) -> None:
        """Clear the cache."""
        with self._lock:
            self._cache.clear()
    
    def cleanup(self) -> int:
        """
        Remove expired items.
        
        Returns:
            Number of items removed.
        """
        with self._lock:
            now = time.time()
            keys_to_remove = [
                k for k, (ts, _) in self._cache.items()
                if now - ts > self.ttl
            ]
            for k in keys_to_remove:
                del self._cache[k]
            return len(keys_to_remove)
