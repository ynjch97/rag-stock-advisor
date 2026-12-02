import argparse
from pathlib import Path
import shutil
import socket
import subprocess

from src.app.stock_advice_workflow import run_stock_advice_workflow


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Stock Advisor MVP 실행 프로그램",
    )
    parser.add_argument(
        "--mode",
        choices=["cli", "web"],
        default="cli",
        help="실행 모드",
    )
    args = parser.parse_args()

    if args.mode == "cli":
        run_cli()
    else:
        run_web()


# React 화면을 준비하고 비어 있는 로컬 포트에서 FastAPI 실행
def run_web() -> None:
    import uvicorn
    from src.web.chat_api import create_app

    frontend = Path(__file__).resolve().parent / "frontend"
    main = frontend / "dist" / "main.html"
    if not main.exists():
        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if npm is None:
            raise SystemExit("Node.js를 설치한 후 웹 모드를 다시 실행해 주세요.")
        if not (frontend / "node_modules").exists():
            subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=frontend, check=True)
        subprocess.run([npm, "run", "build"], cwd=frontend, check=True)
    port = 8000
    while port < 8100:
        with socket.socket() as connection:
            try:
                connection.bind(("127.0.0.1", port))
                break
            except OSError:
                port += 1
    if port == 8100:
        raise SystemExit("8000~8099 포트가 사용 중입니다.")
    print(f"Stock Advisor: http://127.0.0.1:{port}", flush=True)
    uvicorn.run(create_app(), host="127.0.0.1", port=port)


def run_cli() -> None:
    print("RAG Stock Advisor MVP")
    print("질문을 입력하세요. 빈 값으로 Enter를 누르면 종료합니다.")
    print()

    while True:
        question = input("질문: ").strip()

        if not question:
            print("종료합니다.")
            break

        try:
            answer = run_stock_advice_workflow(question)
        except ValueError as error:
            print(f"오류: {error}")
            print()
            continue

        print()
        print(answer)
        print()


if __name__ == "__main__":
    main()
