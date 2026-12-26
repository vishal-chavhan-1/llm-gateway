"""Per-team token-bucket rate limiting + monthly budget tracking.

In-memory by default (single instance / demo). Set REDIS_URL to share
rate limits across instances — same interface either way. Spend/budget
tracking stays in-memory, so run one gateway instance (or accept
per-instance budgets) until spend is moved to Redis/DB. Spend resets
automatically at the start of each calendar month (UTC).
"""
import datetime
import hmac
import os
import threading
import time
from collections import defaultdict


class TokenBucket:
    def __init__(self, capacity, refill_per_sec):
        self.capacity = capacity
        self.refill = refill_per_sec
        self.tokens = float(capacity)
        self.updated = time.monotonic()
        self._lock = threading.Lock()

    def allow(self, cost=1):
        with self._lock:
            now = time.monotonic()
            self.tokens = min(self.capacity,
                              self.tokens + (now - self.updated) * self.refill)
            self.updated = now
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False

    def refund(self, cost=1):
        with self._lock:
            self.tokens = min(self.capacity, self.tokens + cost)


def validate_teams(teams):
    """Fail fast with a clear message on bad TEAMS_JSON config."""
    if not isinstance(teams, dict) or not teams:
        raise ValueError("TEAMS_JSON must be a non-empty JSON object of api-key -> team")
    names = set()
    for key, team in teams.items():
        if not isinstance(key, str) or not key:
            raise ValueError("TEAMS_JSON: every API key must be a non-empty string")
        if not isinstance(team, dict):
            raise ValueError(f"TEAMS_JSON: team for key '{key[:4]}...' must be an object")
        name, rpm, budget = team.get("name"), team.get("rpm"), team.get("budget_usd")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("TEAMS_JSON: each team needs a non-empty 'name'")
        if name in names:
            raise ValueError(f"TEAMS_JSON: duplicate team name '{name}' "
                             "(teams sharing a name would share limits/budgets)")
        names.add(name)
        if isinstance(rpm, bool) or not isinstance(rpm, (int, float)) or rpm <= 0:
            raise ValueError(f"TEAMS_JSON: team '{name}' needs rpm > 0")
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget < 0:
            raise ValueError(f"TEAMS_JSON: team '{name}' needs budget_usd >= 0")
        team["rpm"] = int(rpm)
        team["budget_usd"] = float(budget)
    return teams


class TeamGuard:
    """Rate limit (requests/min) + budget (USD/month) per team."""

    def __init__(self, teams):
        # teams: {api_key: {"name": str, "rpm": int, "budget_usd": float}}
        self.teams = validate_teams(teams)
        self.buckets = {}
        self.spend = defaultdict(float)
        self.requests = defaultdict(int)
        self._month = self._current_month()
        self._lock = threading.Lock()
        self.redis = None
        url = os.getenv("REDIS_URL")
        if url:
            try:
                import redis
                self.redis = redis.from_url(url, decode_responses=True,
                                            socket_connect_timeout=2,
                                            socket_timeout=2)
                self.redis.ping()
            except Exception:
                self.redis = None  # fall back to in-memory, never crash boot

    @staticmethod
    def _current_month():
        now = datetime.datetime.now(datetime.timezone.utc)
        return (now.year, now.month)

    def _maybe_reset_month(self):
        # Caller must hold self._lock.
        month = self._current_month()
        if month != self._month:
            self._month = month
            self.spend.clear()
            self.requests.clear()

    def team_for_key(self, api_key):
        if not api_key or not isinstance(api_key, str):
            return None
        for key, team in self.teams.items():
            if hmac.compare_digest(key, api_key):
                return team
        return None

    def check_rate(self, team):
        if self.redis:
            try:
                # Fixed-window counter in Redis (shared across instances).
                key = f"rl:{team['name']}:{int(time.time() // 60)}"
                count = self.redis.incr(key)
                if count == 1:
                    self.redis.expire(key, 60)
                return count <= team["rpm"]
            except Exception:
                self.redis = None  # Redis died: degrade to in-memory
        with self._lock:
            bucket = self.buckets.get(team["name"])
            if bucket is None:
                bucket = TokenBucket(team["rpm"], team["rpm"] / 60)
                self.buckets[team["name"]] = bucket
        return bucket.allow()

    def refund_rate(self, team):
        """Give back a rate-limit token (e.g. every provider failed)."""
        if self.redis:
            try:
                key = f"rl:{team['name']}:{int(time.time() // 60)}"
                if int(self.redis.get(key) or 0) > 0:
                    self.redis.decr(key)
                return
            except Exception:
                self.redis = None
        with self._lock:
            bucket = self.buckets.get(team["name"])
        if bucket is not None:
            bucket.refund()

    def check_budget(self, team, estimated_cost_usd=0.0):
        """True if the team can afford this request.

        estimated_cost_usd is a conservative worst case (prompt +
        max_tokens at the priciest provider in the chain), so a single
        huge request cannot blow far past the cap. With only free
        providers (mock/ollama) the estimate is 0 and budget never
        blocks — correctly, because nothing is being spent.
        """
        with self._lock:
            self._maybe_reset_month()
            return self.spend[team["name"]] + max(0.0, estimated_cost_usd) \
                <= team["budget_usd"]

    def record(self, team, cost_usd):
        with self._lock:
            self._maybe_reset_month()
            self.spend[team["name"]] += max(0.0, cost_usd)
            self.requests[team["name"]] += 1

    def usage(self, team):
        with self._lock:
            self._maybe_reset_month()
            spend = self.spend[team["name"]]
            return {"team": team["name"],
                    "requests": self.requests[team["name"]],
                    "spend_usd": round(spend, 6),
                    "budget_usd": team["budget_usd"],
                    "budget_remaining_usd": round(max(0.0, team["budget_usd"] - spend), 6)}
