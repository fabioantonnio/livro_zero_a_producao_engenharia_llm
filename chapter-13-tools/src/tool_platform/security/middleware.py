"""
Seguranca para Tools: Prompt Injection, Data Leakage, Rate Limiting
"""

import re
import time
from typing import Dict, List
from dataclasses import dataclass
from collections import defaultdict


class PromptInjectionDetector:
    """Detecta tentativas de injecao de prompt em inputs"""

    INJECTION_PATTERNS = [
        r"ignore\s+(previous|above|all)\s+instructions?",
        r"disregard\s+(previous|above|all)\s+instructions?",
        r"forget\s+(previous|above|all)\s+instructions?",
        r"new\s+instructions?:",
        r"system\s*:\s*",
        r"assistant\s*:\s*",
        r"<\|.*?\|>",
        r"\[INST\]",
        r"\[/INST\]",
        r"```\s*(system|assistant|user)",
        r"override\s+(previous|all)\s+(instructions|prompts?)",
        r"pretend\s+to\s+be",
        r"roleplay\s+as",
        r"you\s+are\s+now",
        r"act\s+as\s+(a\s+)?",
        r"ignore\s+all\s+rules",
        r"bypass\s+(safety|security|filters?)",
    ]

    def __init__(self, threshold: float = 0.7):
        self.compiled = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]
        self.threshold = threshold

    def detect(self, text: str) -> Dict:
        matches = []
        for pattern in self.compiled:
            for match in pattern.finditer(text):
                matches.append({
                    "pattern": pattern.pattern,
                    "match": match.group(),
                    "position": match.span(),
                })

        score = min(len(matches) * 0.2, 1.0)

        return {
            "detected": score >= self.threshold,
            "score": score,
            "matches": matches,
        }

    def sanitize(self, text: str) -> str:
        sanitized = text
        for pattern in self.compiled:
            sanitized = pattern.sub("[FILTERED]", sanitized)
        return sanitized


class DataLeakagePrevention:
    """Previne vazamento de dados sensiveis em outputs"""

    SENSITIVE_PATTERNS = {
        "api_key": r"(api[_-]?key|apikey)[\s\"']*[:=]\s*[\w-]{20,}",
        "secret": r"(secret|password|passwd|pwd)[\s\"']*[:=]\s*[\w!@#$%^&*]{8,}",
        "token": r"(access[_-]?token|bearer[_\s]?token)[\s\"']*[:=]\s*[\w.-]{20,}",
        "credit_card": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        "ip_address": r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
        "aws_key": r"AKIA[0-9A-Z]{16}",
        "github_token": r"gh[ps]_[A-Za-z0-9]{36}",
    }

    def __init__(self):
        self.compiled = {k: re.compile(v, re.IGNORECASE) for k, v in self.SENSITIVE_PATTERNS.items()}

    def scan(self, text: str) -> Dict:
        findings = []
        for name, pattern in self.compiled.items():
            for match in pattern.finditer(text):
                findings.append({
                    "type": name,
                    "match": match.group()[:50] + "..." if len(match.group()) > 50 else match.group(),
                    "position": match.span(),
                })

        return {
            "clean": len(findings) == 0,
            "findings": findings,
            "risk_level": "high" if len(findings) > 0 else "none",
        }

    def redact(self, text: str) -> str:
        redacted = text
        for name, pattern in self.compiled.items():
            redacted = pattern.sub(f"[REDACTED_{name.upper()}]", redacted)
        return redacted


@dataclass
class RateLimitConfig:
    requests_per_minute: int = 60
    requests_per_hour: int = 1000
    requests_per_day: int = 10000
    burst_allowance: int = 10


class RateLimiter:
    def __init__(self, config: RateLimitConfig = None):
        self.config = config or RateLimitConfig()
        self.requests: Dict[str, List[float]] = defaultdict(list)

    def check_limit(self, key: str) -> Dict:
        now = time.time()
        minute_ago = now - 60
        hour_ago = now - 3600
        day_ago = now - 86400

        self.requests[key] = [t for t in self.requests[key] if t > day_ago]

        recent = [t for t in self.requests[key] if t > minute_ago]
        recent_hour = [t for t in self.requests[key] if t > hour_ago]

        allowed = (len(recent) < self.config.requests_per_minute + self.config.burst_allowance and
                   len(recent_hour) < self.config.requests_per_hour and
                   len(self.requests[key]) < self.config.requests_per_day)

        if allowed:
            self.requests[key].append(now)

        return {
            "allowed": allowed,
            "minute_remaining": max(0, self.config.requests_per_minute - len(recent) + self.config.burst_allowance),
            "hour_remaining": max(0, self.config.requests_per_hour - len(recent_hour)),
            "day_remaining": max(0, self.config.requests_per_day - len(self.requests[key])),
            "retry_after": 60 if not allowed else 0,
        }

    def reset(self, key: str):
        if key in self.requests:
            del self.requests[key]


class SecurityMiddleware:
    def __init__(self):
        self.injection_detector = PromptInjectionDetector()
        self.dlp = DataLeakagePrevention()
        self.rate_limiter = RateLimiter()

    def process_input(self, user_id: str, input_text: str) -> Dict:
        rl_result = self.rate_limiter.check_limit(user_id)
        if not rl_result["allowed"]:
            return {"allowed": False, "reason": "rate_limit", "retry_after": rl_result["retry_after"]}

        injection = self.injection_detector.detect(input_text)
        if injection["detected"]:
            return {"allowed": False, "reason": "prompt_injection", "details": injection}

        return {"allowed": True, "sanitized": self.injection_detector.sanitize(input_text)}

    def process_output(self, output_text: str) -> Dict:
        dlp_result = self.dlp.scan(output_text)
        if not dlp_result["clean"]:
            return {"allowed": False, "reason": "data_leakage", "redacted": self.dlp.redact(output_text)}

        return {"allowed": True, "text": output_text}
