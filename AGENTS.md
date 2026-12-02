# 폴더 구조 및 파일 설명
- 프로젝트에 대한 자세한 설명은 `README.md` 참고
``` bash
README.md                           # 개발 관련 내용
AGENTS.md                           # 개발 규칙
.env                                # 환경변수 관리 (API 키 정보)
.venv                               # 가상환경
main.py                             # 프로그램 시작 파일 (질문을 입력받고 전체 흐름을 실행)
requirements.txt                    # Python 패키지 목록

docs/                               # 개발 관련 문서 정리
  dev_log.md

data/
  sample/
    sample_stocks.json              # MVP용 샘플 주가 데이터
    sample_news.json                # MVP용 샘플 뉴스 데이터
    
  raw/
    prices/                         # 수집한 원본 주가 데이터
    news/                           # 수집한 원본 뉴스 데이터

  processed/
    prices/                         # 전처리된 주가 데이터
    news/                           # 전처리된 뉴스 데이터

  chunks/
    news/                           # 청킹된 뉴스 데이터

  vector_store/
    faiss/
      stock_advisor.index           # FAISS 벡터 인덱스 파일
      stock_advisor_metadata.json   # FAISS 벡터와 원문 청크 매핑 메타데이터
  
  bm25/
    stock_advisor_tokens.json       # 동일 청크 목록의 ID, 토큰, BM25 설정

src/
  __init__.py

  config/
    __init__.py
    paths.py                        # data/raw, processed, chunks, vector_store 경로 관리
    settings.py                     # .env 로딩 및 앱 설정 관리
    
  app/
    __init__.py
    stock_advice_workflow.py        # 질문 분석부터 최종 응답까지 전체 흐름 실행
    rag_indexing_workflow.py        # 수집/전처리/청킹/임베딩/FAISS 저장 흐름 실행

  domain/
    __init__.py
    stock_models.py                 # 주가 데이터 구조
    news_models.py                  # 뉴스 데이터 구조
    advice_models.py                # 질문 분석, 실행 계획 구조

  data_loaders/
    __init__.py
    sample_stock_loader.py          # data/sample/sample_stocks.json 읽기
    sample_news_loader.py           # data/sample/sample_news.json 읽기
    stock_reference_loader.py       # 저장된 매핑 파일 로딩

  collectors/
    __init__.py
    stock_token_manager.py          # 주가 데이터 수집용 토큰 발급 및 캐시 구현
    stock_collector.py              # 주가 데이터 수집 및 저장
    stock_reference_collector.py    # 전체 종목 수집 및 매핑 파일 저장·갱신
    news_collector.py               # 뉴스 데이터 수집 및 저장

  preprocessing/
    __init__.py
    stock_preprocessor.py           # 주가 데이터 전처리 및 저장
    news_preprocessor.py            # 뉴스 데이터 전처리 및 저장
    text_cleaner.py                 # 뉴스 데이터 본문/요약본 텍스트 정제

  chunking/
    __init__.py
    document_chunker.py             # 문서 청킹

  embeddings/
    __init__.py
    embedding_service.py            # 임베딩 입력 구성, 배치 처리, 결과 벡터 취합 및 검증
    embedding_model_client.py       # OpenAI 임베딩 API 호출, 클라이언트 재사용, 오류 처리

  indexing/
    __init__.py
    news_indexer.py                 # 청킹 파일 로딩·파일 간 중복 정리·최신 기사 선택
                                    # 동일한 청크 목록으로 임베딩·FAISS·BM25 구축 및 저장을 조립
    faiss_index.py                  # 벡터 정규화, FAISS 인덱스 생성·저장·로드
    bm25_index.py                   # Kiwi 공통 토큰화, BM25 인덱스 생성·저장·로드

  search/
    __init__.py
    vector_search.py                # FAISS 벡터 유사도 검색
    keyword_search.py               # 키워드/BM25 검색
    hybrid_search.py                # Keyword Search + FAISS Vector Search 결합
    search_result_ranker.py         # 검색 결과 재정렬

  agents/
    __init__.py
    stock_advisor_agent.py          # 최종 투자 판단 지원 Agent

  parsers/
    __init__.py
    llm_question_analyzer.py        # 사용자 질문을 OpenAI LLM 으로 분석/구조화
    llm_stock_discovery_analyzer.py # 검색한 뉴스 원문에서 기업 후보, 선정 이유, 인용 근거 추출
    stock_question_parser.py        # 사용자 질문에서 종목명, 의도, 기간 추출 -> ParsedQuestion 반환

  services/
    __init__.py
    stock_context_service.py        # 주가/뉴스/Hybrid Search 결과를 분석 컨텍스트로 구성
    stock_advice_service.py         # 자연어 투자 분석 응답 생성
    stock_discovery_service.py      # 기업 후보 추출 -> 기준정보 코드 매핑
                                    # 중복 제거, 실제 인용 검증
    execution_budget.py             # Agent 처리의 남은 시간 확인, HTTP 요청 시간 제한

  web/
    __init__.py
    chat_api.py                     # FastAPI 앱, 질문·중지 API, 빌드된 웹 페이지 제공
    chat_runner.py                  # 별도 프로세스에서 workflow 실행·중지·정리, 동시 실행 제한
  
frontend/
  main.html                         # 웹 페이지의 HTML, React가 표시될 root 영역
  package.json                      # 필요한 패키지 목록과 실행 명령(build, test 등)을 정의
  package-lock.json                 # 설치한 패키지와 하위 의존성 버전 기록
  vite.config.js                    # 프런트엔드 개발 서버/빌드 설정, /api 요청을 FastAPI로 전달
  playwright.config.js              # 브라우저 테스트 환경, 화면 크기, 결과 저장 경로 설정
  src/
    main.jsx                        # React 채팅 화면, 질문 전송/중지/대화 표시/Markdown 렌더링
    styles.css                      # 화면의 스타일 정의
```

# 개발 완료 시 예상 질문 유형
- A 종목 사도 될까?
- A 종목 하락하는 이유 뭐야?

# 코딩 스타일 규칙
- 파일명 : snake_case.py
- 함수명 : snake_case (내부 함수는 앞에 _ 추가)
- 클래스명 : PascalCase
- 4-space indentation (4칸 들여쓰기를 사용)

# 보안 관련
- 비밀키는 환경 변수 사용 `OPENAI_API_KEY=<your-key>`
- 개인정보, 유료 API 응답 등은 올리지 말 것

# 테스트 관련
- 단순 모델 정의(`src/domain`), 환경변수 로딩 및 경로 관리(`src/config`) 등은 테스트 파일을 생성할 필요 없음
- `pytest` 사용

# 주의사항
- 함수 이름을 실제 역할 기준으로 지을 것
  - get_data() 보다는 retrieve_policy_documents()
- 문서 파싱, 임베딩, CSV 처리 등은 검증된 라이브러리 사용
- API 키를 코드에 직접 작성하지 말 것
- 테스트 코드 : `tests/test_<module>.py`와 같은 명명 규칙을 따름
- `README.md`, `dev_log.md`는 건드리지 말 것

# 컨텍스트 구성
``` plain
✅ 질문 내용
- 대상 종목 : 
- 질문 의도 :
- 분석 기간 : 

📌 데이터 요약
- ~ 기간의 주가 데이터
- ~ 기간의 뉴스 데이터

🔍 주가 분석
- 종가, 거래량, 고가, 저가, 시가 등 raw 데이터 제공
- 최근 n거래일 상승 등 trend 데이터 제공

🔍 뉴스 분석
- 전반적인 뉴스 평가 : 긍정/중립/부정
  - 이유 : ~
- [뉴스 제목] 내용 요약 (링크)
- 위 감성 평가는 제공된 기사 내용에 대한 해석이며, 주가 움직임을 보장하지 않습니다.

⚖️ 주가와 뉴스의 연관성
- 상승/하락 원인 분석
- 뉴스 내용 요약 정리 등

📝 결론
- 질문에 대한 최종 결론 응답 내용 생성
- 투자 판단 안내: 위 내용은 제공된 컨텍스트 기반 분석 및 모델 해석일 뿐, 투자 손익을 보장하지 않습니다. 최종 판단은 사용자 책임입니다.

📚 출처
- 출처 요약 정리
```

<!--
최종 폴더 구조 예상
(추후 변동될 가능성 있음)

```
data/
  raw/
    reports/                         # 수집한 원본 리포트 데이터
    disclosures/                     # 수집한 원본 공시 데이터
    financials/                      # 수집한 원본 재무 데이터

  processed/
    reports/                         # 전처리된 리포트 데이터
    disclosures/                     # 전처리된 공시 데이터
    financials/                      # 전처리된 재무 데이터

  chunks/
    reports/                         # 청킹된 리포트 문서
    disclosures/                     # 청킹된 공시 문서
    financials/                      # 청킹된 재무 문서

src/
  __init__.py

  domain/
    __init__.py
    embedding_models.py              # 임베딩 결과 데이터 구조
    search_models.py                 # 검색 결과, Hybrid Search 결과 구조

  collectors/
    __init__.py
    report_collector.py              # 증권사 리포트/전망 데이터 수집
    disclosure_collector.py          # 공시 데이터 수집

  data_loaders/
    __init__.py
    json_document_loader.py          # JSON 문서 로딩 공통 기능

  preprocessing/
    __init__.py
    text_cleaner.py                  # 본문 정제, 불필요 문자 제거
    document_normalizer.py           # 문서 필드 표준화
    metadata_extractor.py            # 종목명, 날짜, 출처 등 메타데이터 추출

  chunking/
    __init__.py
    document_chunker.py              # 문서 청킹
    chunk_strategy.py                # 토큰/문단/문장 기준 청킹 전략

  agents/
    __init__.py
    stock_advisor_agent.py           # 최종 투자 판단 지원 Agent
    data_retrieval_agent.py          # FAISS/키워드 검색 및 데이터 조회 담당 Agent
    risk_analysis_agent.py           # 리스크 요인 분석 Agent
```
-->