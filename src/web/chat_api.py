from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.config.paths import PROJECT_ROOT
from src.web.chat_runner import ChatRunner


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    question: str = Field(min_length=1, max_length=8000)

    # 빈 문자열·공백 질문은 workflow 실행 전에 거부
    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("질문을 입력해 주세요.")
        return value.strip()


# API와 빌드된 React 페이지를 같은 주소에서 제공하여 별도 CORS 설정 없이 실행
def create_app(runner: ChatRunner | None = None, frontend_dir: Path | None = None) -> FastAPI:
    runner = runner if runner is not None else ChatRunner()
    directory = frontend_dir if frontend_dir is not None else PROJECT_ROOT / "frontend" / "dist"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await runner.close()

    app = FastAPI(title="Stock Advisor", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    # 외부 웹 페이지에서 로컬 유료 API 실행·중지를 요청하지 못하도록 Origin 검증
    @app.middleware("http")
    async def check_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "허용되지 않은 요청 출처입니다."}, status_code=403)
        return await call_next(request)

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request):
        try:
            return await runner.run(str(payload.request_id), payload.question, request.is_disconnected)
        except (RuntimeError, ValueError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from None

    @app.post("/api/chat/{request_id}/stop")
    async def stop(request_id: UUID):
        return await runner.stop(str(request_id))

    @app.get("/", include_in_schema=False)
    async def page():
        if not (directory / "main.html").is_file():
            raise HTTPException(status_code=503, detail="frontend에서 npm run build를 먼저 실행해 주세요.")
        return FileResponse(directory / "main.html", headers={"Cache-Control": "no-cache"})

    app.mount("/assets", StaticFiles(directory=directory / "assets", check_dir=False), name="assets")
    return app
