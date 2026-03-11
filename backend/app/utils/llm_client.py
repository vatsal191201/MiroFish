"""
LLM client wrapper
Unified calls using OpenAI format
"""

import json
import re
import time
import threading
from typing import Optional, Dict, Any, List
from openai import OpenAI, RateLimitError, APIStatusError

from ..config import Config
from ..utils.logger import get_logger

logger = get_logger('mirofish.llm_client')


class LLMClient:
    """LLM client with built-in rate limiting and retry for OpenRouter FREE plan (5 req/min)"""

    # Class-level rate limiter shared across all instances
    _lock = threading.Lock()
    _last_request_time = 0.0
    _min_request_interval = 13.0  # seconds between requests (5 req/min = 12s, add 1s buffer)

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None
    ):
        self.api_key = api_key or Config.LLM_API_KEY
        self.base_url = base_url or Config.LLM_BASE_URL
        self.model = model or Config.LLM_MODEL_NAME

        if not self.api_key:
            raise ValueError("LLM_API_KEY not configured")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def _wait_for_rate_limit(self):
        """Enforce minimum interval between API requests to stay under rate limit."""
        with LLMClient._lock:
            now = time.time()
            elapsed = now - LLMClient._last_request_time
            if elapsed < LLMClient._min_request_interval:
                wait_time = LLMClient._min_request_interval - elapsed
                logger.info(f"Rate limiter: waiting {wait_time:.1f}s before next API call")
                time.sleep(wait_time)
            LLMClient._last_request_time = time.time()
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        response_format: Optional[Dict] = None
    ) -> str:
        """
        Send chat request
        
        Args:
            messages: Message list
            temperature: Temperature parameter
            max_tokens: Max tokens
            response_format: Response format (e.g. JSON mode)
            
        Returns:
            Model response text
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if response_format:
            kwargs["response_format"] = response_format

        max_retries = 5
        for attempt in range(max_retries + 1):
            self._wait_for_rate_limit()
            try:
                logger.info(f"LLM API call attempt {attempt + 1}/{max_retries + 1}")
                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                # Some models (e.g. MiniMax M2.5) include <think> reasoning content that needs to be removed
                content = re.sub(r'<think>[\s\S]*?</think>', '', content).strip()
                return content
            except (RateLimitError, APIStatusError) as e:
                if isinstance(e, APIStatusError) and e.status_code != 429:
                    raise  # Only retry 429 errors
                if attempt == max_retries:
                    logger.error(f"Rate limit still exceeded after {max_retries} retries")
                    raise
                wait = 15 + attempt * 10  # 15s, 25s, 35s, 45s, 55s
                logger.warning(f"Rate limit hit (attempt {attempt + 1}/{max_retries}), waiting {wait}s... Error: {e}")
                time.sleep(wait)
    
    def chat_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """
        Send chat request and return JSON
        
        Args:
            messages: Message list
            temperature: Temperature parameter
            max_tokens: Max tokens
            
        Returns:
            Parsed JSON object
        """
        response = self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"}
        )
        # Clean up markdown code block markers
        cleaned_response = response.strip()
        cleaned_response = re.sub(r'^```(?:json)?\s*\n?', '', cleaned_response, flags=re.IGNORECASE)
        cleaned_response = re.sub(r'\n?```\s*$', '', cleaned_response)
        cleaned_response = cleaned_response.strip()

        try:
            return json.loads(cleaned_response)
        except json.JSONDecodeError:
            # Attempt to repair truncated JSON (e.g. unterminated string from max_tokens cutoff)
            repaired = cleaned_response
            # Close any unterminated string
            if repaired.count('"') % 2 != 0:
                repaired += '"'
            # Balance braces and brackets
            open_braces = repaired.count('{') - repaired.count('}')
            open_brackets = repaired.count('[') - repaired.count(']')
            repaired += ']' * max(0, open_brackets)
            repaired += '}' * max(0, open_braces)
            try:
                logger.warning("JSON was truncated, attempted repair")
                return json.loads(repaired)
            except json.JSONDecodeError:
                raise ValueError(f"Invalid JSON format returned by LLM: {cleaned_response[:500]}...")

