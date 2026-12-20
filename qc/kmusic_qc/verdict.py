"""판정 규칙.

세 가지 판정만 쓴다.
- PASS   (합격)
- FAIL   (불합격)
- REVIEW (사람 확인 필요)
그리고 입력이 없어 검사하지 못한 경우 SKIP(검사 불가)을 따로 둔다.

핵심 규칙: **검증되지 않은 임계값(validated=false)은 확정 기준으로 쓰지 않는다.**
그런 임계값을 넘으면 FAIL 이 아니라 REVIEW 로만 표시한다.
FAIL 은 validated=true 인 임계값(디지털 클리핑처럼 기술적으로 확정된 것,
또는 프로젝트 규칙으로 문서화된 것)을 넘었을 때만 나온다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

PASS = "PASS"
FAIL = "FAIL"
REVIEW = "REVIEW"
SKIP = "SKIP"

LABEL_KO = {
    PASS: "합격",
    FAIL: "불합격",
    REVIEW: "사람 확인 필요",
    SKIP: "검사 불가",
}

_ORDER = {PASS: 0, SKIP: 1, REVIEW: 2, FAIL: 3}


@dataclass
class Rule:
    """임계값 하나. thresholds.toml 의 한 항목."""

    key: str
    value: float
    validated: bool
    direction: str  # "max": 값이 value 보다 크면 위반, "min": 작으면 위반
    source: str = ""
    unit: str = ""

    def violated(self, x: float | None) -> bool:
        if x is None:
            return False
        return x > self.value if self.direction == "max" else x < self.value


@dataclass
class RuleHit:
    key: str
    measured: float | None
    threshold: float
    direction: str
    validated: bool
    violated: bool
    unit: str
    source: str
    outcome: str  # 이 규칙 하나가 낸 판정


@dataclass
class CheckResult:
    name: str  # 기계용 이름
    title: str  # 한국어 제목
    status: str = PASS
    summary: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    rules: list[RuleHit] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)  # 의심 구간
    notes: list[str] = field(default_factory=list)  # 추정·한계 설명

    def apply(self, rule: Rule, measured: float | None) -> str:
        """규칙을 적용하고 상태를 갱신. 검증 안 된 규칙은 REVIEW 까지만."""
        if measured is None:
            outcome = SKIP
            violated = False
        else:
            violated = rule.violated(measured)
            if not violated:
                outcome = PASS
            elif rule.validated:
                outcome = FAIL
            else:
                outcome = REVIEW
        self.rules.append(
            RuleHit(
                key=rule.key,
                measured=None if measured is None else round(float(measured), 3),
                threshold=rule.value,
                direction=rule.direction,
                validated=rule.validated,
                violated=violated,
                unit=rule.unit,
                source=rule.source,
                outcome=outcome,
            )
        )
        if outcome != SKIP:
            self.escalate(outcome)
        return outcome

    def escalate(self, status: str) -> None:
        if _ORDER[status] > _ORDER[self.status]:
            self.status = status

    def skip(self, reason: str) -> "CheckResult":
        self.status = SKIP
        self.summary = reason
        return self

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status_ko"] = LABEL_KO[self.status]
        return d


def overall(results: list[CheckResult]) -> str:
    """전체 판정. 하나라도 FAIL 이면 FAIL. FAIL 없이 REVIEW 나 SKIP 이 있으면 REVIEW."""
    statuses = {r.status for r in results}
    if FAIL in statuses:
        return FAIL
    if REVIEW in statuses or SKIP in statuses:
        return REVIEW
    return PASS
