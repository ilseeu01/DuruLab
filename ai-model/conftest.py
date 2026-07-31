"""pytest가 server/를 import 루트로 잡게 하는 파일.

이게 없으면 `cd server && uv run pytest`에서 `from app...`이 실패한다
(pytest는 테스트 파일이 있는 디렉터리를 sys.path에 넣기 때문).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
