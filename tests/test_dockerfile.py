"""Docker 部署文件静态回归（本机无 Docker，真实 build 未验证）。

只断言可静态核对的事实：COPY 来源存在、生产依赖不含 pytest、
构建上下文排除私有/无关目录、非 root + 健康检查 + compose 只读挂载数据。
隔离 staging 实跑冒烟见 docs/PROJECT_STATUS.md 本轮记录，不在此冒充镜像验证。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_dockerfile_copy_sources_exist():
    sources = []
    for line in _read("Dockerfile").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "COPY":
            sources.extend(parts[1:-1])
    assert sources, "Dockerfile 应有 COPY 指令"
    for src in sources:
        assert (ROOT / src).exists(), f"COPY 来源不存在: {src}"


def test_production_requirements_exclude_pytest():
    prod = _read("requirements.txt").lower()
    assert "pytest" not in prod
    dev = _read("requirements-dev.txt").lower()
    assert "pytest" in dev and "-r requirements.txt" in dev
    # CI 需要 pytest，必须装 dev 依赖而非生产依赖
    assert "requirements-dev.txt" in _read(".github/workflows/ci.yml")


def test_dockerignore_excludes_private_and_irrelevant():
    ignored = {ln.strip() for ln in _read(".dockerignore").splitlines() if ln.strip()}
    # resume/ 与根目录私下 markdown 不得进构建上下文（即使未 COPY 进镜像）
    for entry in ("resume/", "data/", ".venv/", "tests/", "docs/",
                  "screenshots/", "*.md", ".env"):
        assert entry in ignored, f".dockerignore 缺少 {entry}"


def test_dockerfile_runs_non_root_with_healthcheck():
    dockerfile = _read("Dockerfile")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile and "/health" in dockerfile
    assert "timeout=3" in dockerfile  # urlopen 自带超时，不只靠 HEALTHCHECK 杀进程
    assert "PYTHONUNBUFFERED=1" in dockerfile


def test_compose_mounts_data_readonly():
    compose = _read("docker-compose.yml")
    assert "./data:/app/data:ro" in compose
    assert '"8000:8000"' in compose
