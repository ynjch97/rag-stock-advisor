import asyncio
from collections import deque
from dataclasses import dataclass, field
import multiprocessing
from multiprocessing.connection import Connection
import traceback
from typing import Any, Awaitable, Callable


# 별도 프로세스에서 기존 workflow 실행; 인덱스 세트 교체 중에는 중지 요청을 잠시 대기
def _run_advice_worker(question: str, sender: Connection, publication_lock: Any) -> None:
    try:
        from src.indexing import news_indexer
        from src.app.stock_advice_workflow import run_stock_advice_workflow

        publish_files = news_indexer._publish_files

        def protected_publish(files: list) -> None:
            with publication_lock:
                publish_files(files)

        news_indexer._publish_files = protected_publish
        answer = run_stock_advice_workflow(question)
        sender.send({"status": "completed", "answer": answer})
    except Exception:
        traceback.print_exc()
        sender.send({"status": "error", "error": "분석을 완료하지 못했습니다. 서버 터미널의 오류를 확인해 주세요."})
    finally:
        sender.close()


@dataclass
class _ChatJob:
    request_id: str
    process: Any
    receiver: Connection
    publication_lock: Any
    cancelled: bool = False
    closed: bool = False
    cleanup_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


# 중지 시 해당 프로세스만 종료·회수하며 파이프와 락은 다음 질문에 재사용하지 않음
def _close_job(job: _ChatJob, cancel: bool) -> None:
    if not cancel:
        job.process.join(timeout=1)
    with job.publication_lock:
        if job.process.is_alive():
            job.process.terminate()
    job.process.join(timeout=5)
    if job.process.is_alive():
        job.process.kill()
        job.process.join()
    job.receiver.close()
    job.process.close()


class ChatRunner:
    # 공유 데이터·인덱스 충돌 방지를 위해 웹 서버당 분석은 한 건만 실행
    def __init__(self) -> None:
        self._context = multiprocessing.get_context("spawn")
        self._job: _ChatJob | None = None
        self._stopped_ids: deque[str] = deque(maxlen=128)
        self._used_ids: deque[str] = deque(maxlen=128)

    # 작업을 시작하고 결과·연결 종료·중지 요청 중 하나가 발생할 때까지 대기
    async def run(
        self, request_id: str, question: str,
        disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> dict:
        if request_id in self._used_ids:
            raise ValueError("이미 사용한 요청 ID입니다.")
        if request_id in self._stopped_ids:
            return {"request_id": request_id, "status": "stopped"}
        if self._job is not None:
            raise RuntimeError("다른 분석을 처리 중입니다. 완료 후 다시 전송해 주세요.")
        receiver, sender = self._context.Pipe(duplex=False)
        lock = self._context.Lock()
        process = self._context.Process(target=_run_advice_worker, args=(question, sender, lock), daemon=True)
        job = _ChatJob(request_id, process, receiver, lock)
        try:
            process.start()
        except BaseException:
            receiver.close()
            sender.close()
            process.close()
            raise
        sender.close()
        self._job = job
        self._used_ids.append(request_id)
        result = {"status": "error", "error": "분석 작업이 예기치 않게 종료되었습니다."}
        try:
            while not job.cancelled:
                try:
                    if receiver.poll():
                        result = receiver.recv()
                        break
                except (EOFError, OSError):
                    break
                if not process.is_alive():
                    break
                if disconnected is not None and await disconnected():
                    job.cancelled = True
                    break
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            job.cancelled = True
            raise
        finally:
            await self._cleanup(job, cancel=job.cancelled)
        if job.cancelled:
            return {"request_id": request_id, "status": "stopped"}
        return {**result, "request_id": request_id}

    # 시작보다 중지가 먼저 도착하는 경우도 기록하여 뒤늦은 실행을 방지
    async def stop(self, request_id: str) -> dict:
        self._stopped_ids.append(request_id)
        job = self._job
        if job is not None and job.request_id == request_id:
            job.cancelled = True
            await self._cleanup(job, cancel=True)
        return {"request_id": request_id, "status": "stopped"}

    # 서버 종료 시 실행 중인 분석 프로세스 회수
    async def close(self) -> None:
        if self._job is not None:
            await self.stop(self._job.request_id)

    # 중지 요청과 정상 완료가 겹쳐도 프로세스는 한 번만 정리
    async def _cleanup(self, job: _ChatJob, *, cancel: bool) -> None:
        async with job.cleanup_lock:
            if not job.closed:
                await asyncio.to_thread(_close_job, job, cancel)
                job.closed = True
                if self._job is job:
                    self._job = None
