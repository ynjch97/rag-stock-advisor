from copy import deepcopy
from dataclasses import replace
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from openai import APIConnectionError
import pytest

from src.config.settings import settings
from src.services import stock_advice_service as service
from src.services.stock_advice_service import (
    generate_stock_advice, generate_stock_advice_by_llm, generate_stock_comparison_advice,
)


# 주가·뉴스를 응답 템플릿에 넣을 최소 컨텍스트 제공
def _context(news=None, intent="general_analysis", change_rate=1):
    return {
        "question": {"intent": intent},
        "stock": {"stock_name": "삼성전자", "current_price": 100, "base_date": "2026-11-01",
                  "trend": "최근 5거래일 상승", "change_rate": change_rate, "price_type": "close"},
        "stock_trend": None, "news": news or [],
        "summary": {"news_count": 1 if news else 0, "news_chunk_count": len(news or [])},
        "data_sources": {"stock": "toss", "news": "hybrid_search"},
    }


# 동일 기사의 청크를 본문 순서로 묶고 출처·URL을 한 번만 표시
def test_response_groups_article_chunks_and_shows_source():
    base = {"title": "실적 기사", "published_date": "2026-11-01", "publisher": "경제신문",
            "url": "https://example.test/article", "news_id": "article"}
    context = _context([dict(base, content="뒤 본문", chunk_index=2), dict(base, content="첫 본문", chunk_index=1)])
    before = deepcopy(context)
    answer = generate_stock_advice(context)
    assert answer.count("- 실적 기사:") == 1
    assert "첫 본문\n뒤 본문" in answer
    assert answer.count("https://example.test/article") == 1
    assert "경제신문 | 2026-11-01" in answer
    assert "관련 기사 1건" in answer
    assert "샘플" not in answer and "등락률" not in answer
    assert context == before


# 템플릿 출력은 발췌하되 원본 컨텍스트의 본문은 잘라내지 않음
def test_response_excerpt_does_not_truncate_context():
    news = [{"title": "기사", "content": "가" * 500, "published_date": "2026-11-01"}]
    context = _context(news)
    answer = generate_stock_advice(context)
    assert "가" * 300 + "..." in answer
    assert len(context["news"][0]["content"]) == 500


# 빈 실제 뉴스와 샘플 뉴스 표시를 구분하고 기존 summary 입력도 수용
def test_empty_news_and_sample_summary():
    assert "확인된 관련 뉴스는 없습니다." in generate_stock_advice(_context())
    context = _context([{"title": "샘플 기사", "summary": "샘플 요약", "published_date": "2026-11-01"}])
    context["data_sources"]["news"] = "sample"
    answer = generate_stock_advice(context)
    assert "샘플 뉴스 흐름은" in answer and "샘플 요약" in answer


# 정상적인 조사 종료 안내와 실제 데이터 한계를 별도 제목으로 표시
@pytest.mark.parametrize("issues", [[], ["Agent 처리 실패 (ValueError)."]])
def test_processing_notice_is_separate_from_data_limitations(issues):
    notice = "추가 기사·근거가 늘지 않아 반복 조사를 종료했습니다."
    context = _context()
    context.update(issues=issues, processing_notices=[notice])
    answer = generate_stock_advice(context)
    assert f"처리 안내:\n- {notice}" in answer
    assert ("데이터 확인 한계:" in answer) == bool(issues)
    if issues:
        assert notice not in answer.split("데이터 확인 한계:")[1].split("처리 안내:")[0]


# 상승·하락 질문에서도 내부 등락률 값은 노출하지 않고 인과관계를 단정하지 않음
@pytest.mark.parametrize("intent, rate, expected", [
    ("rise_reason", 1, "상승은 확인되지만"), ("rise_reason", -1, "뚜렷한 상승이 확인되지"),
    ("decline_reason", -1, "하락은 확인되지만"), ("decline_reason", 1, "뚜렷한 하락이 확인되지"),
])
def test_direction_intent_responses(intent, rate, expected):
    answer = generate_stock_advice(_context(intent=intent, change_rate=rate))
    assert expected in answer
    assert "등락률" not in answer and "%" not in answer


# 비교 기간이 다르면 강세 종목을 확정하지 않음
def test_comparison_requires_matching_periods():
    first, second = _context(), _context()
    first["stock_trend"] = {"stock_name": "삼성전자", "base_date": "2026-11-01", "recent_days": 5,
                            "recent_change_rate": 1}
    second["stock_trend"] = {"stock_name": "SK하이닉스", "base_date": "2026-11-02", "recent_days": 5,
                             "recent_change_rate": 2}
    assert "상대 흐름을 확정하지 않았습니다" in generate_stock_comparison_advice([first, second])


# 실제 API 호출 없이 응답 생성 전용 클라이언트 제공
@pytest.fixture
def advice_client():
    client = Mock()
    client.with_options.return_value = client
    client.responses.create.return_value = SimpleNamespace(status="completed", output_text="  분석 응답\n")
    return client


# 단일·복수 컨텍스트의 근거를 보존하고 실행 이력은 제외하며 입력은 변경하지 않음
@pytest.mark.parametrize("count", [1, 2])
def test_llm_advice_uses_contexts_and_existing_model_settings(advice_client, count):
    context = _context([{"title": "기사", "content": "원문 본문", "published_date": "2026-11-01",
                         "url": "https://example.test/article"}])
    context.update(issues=["추가 조회 실패"], processing_notices=["반복 종료"],
                   discovery_candidate={"selection_reason": "사업 근거"},
                   news_search_status="found", agent_history=[{"reason": "제외할 실행 이력"}])
    contexts = [deepcopy(context) for _ in range(count)]
    before = deepcopy(contexts)
    config = replace(settings, openai_api_key=None, openai_model="gpt-5-mini", openai_reasoning="low")

    assert generate_stock_advice_by_llm(contexts, app_settings=config, client=advice_client) == "분석 응답"

    request = advice_client.responses.create.call_args.kwargs
    payload = json.loads(request["input"])
    assert len(payload["contexts"]) == count
    for item in payload["contexts"]:
        assert item["stock"] == context["stock"]
        assert item["news"] == context["news"]
        assert item["issues"] == context["issues"]
        assert item["processing_notices"] == context["processing_notices"]
        assert item["discovery_candidate"] == context["discovery_candidate"]
        assert "agent_history" not in item
    assert request["model"] == "gpt-5-mini" and request["reasoning"] == {"effort": "low"}
    assert request["instructions"] == service.ADVICE_INSTRUCTIONS
    assert "change_rate" in request["instructions"] and "positive/neutral/negative" in request["instructions"]
    assert request["store"] is False and "tools" not in request
    assert advice_client.with_options.call_args.kwargs["max_retries"] == 0
    assert contexts == before


def test_llm_advice_omits_reasoning_for_unsupported_model(advice_client):
    config = replace(settings, openai_model="gpt-4o")
    generate_stock_advice_by_llm([_context()], app_settings=config, client=advice_client)
    assert "reasoning" not in advice_client.responses.create.call_args.kwargs


@pytest.mark.parametrize("contexts", [None, [], {}, [None], [{}]])
def test_llm_advice_rejects_invalid_contexts(advice_client, contexts):
    with pytest.raises(ValueError, match="requires contexts"):
        generate_stock_advice_by_llm(contexts, client=advice_client)
    advice_client.responses.create.assert_not_called()


def test_llm_advice_requires_api_key(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(service, "_get_advice_client", factory)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        generate_stock_advice_by_llm([_context()], app_settings=replace(settings, openai_api_key=None))
    factory.assert_not_called()


@pytest.mark.parametrize("status, text", [("incomplete", "미완료 응답"), ("completed", ""),
                                         ("completed", "  "), ("completed", None)])
def test_llm_advice_rejects_incomplete_or_empty_response(advice_client, status, text):
    advice_client.responses.create.return_value = SimpleNamespace(status=status, output_text=text)
    with pytest.raises(ValueError, match="completed nonempty response"):
        generate_stock_advice_by_llm([_context()], client=advice_client)


def test_llm_advice_api_error_is_sanitized(advice_client):
    advice_client.responses.create.side_effect = APIConnectionError(
        message="private API detail", request=httpx.Request("POST", "https://example.test"),
    )
    with pytest.raises(ValueError, match="APIConnectionError") as caught:
        generate_stock_advice_by_llm([_context()], client=advice_client)
    assert "private API detail" not in str(caught.value)


def test_llm_advice_expired_deadline_blocks_request(advice_client):
    with pytest.raises(TimeoutError):
        generate_stock_advice_by_llm([_context()], client=advice_client, deadline=time.monotonic() - 1)
    advice_client.responses.create.assert_not_called()


def test_llm_advice_client_is_reused(monkeypatch):
    service._get_advice_client.cache_clear()
    factory = Mock()
    monkeypatch.setattr(service, "OpenAI", factory)
    monkeypatch.setattr(service.atexit, "register", Mock())
    try:
        assert service._get_advice_client("test-key") is service._get_advice_client("test-key")
        factory.assert_called_once_with(api_key="test-key", max_retries=0, timeout=20.0)
    finally:
        service._get_advice_client.cache_clear()
