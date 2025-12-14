#!/usr/bin/env python3
"""
Claude Batch API를 사용한 뉴스 기사 스탠스 라벨링 스크립트

사용법:
    # 1. 배치 파일 생성만
    python scripts/labeling/claude_batch_labeling.py --input data/articles.csv --create-only

    # 2. 전체 프로세스 (생성 + 제출 + 대기 + 다운로드)
    python scripts/labeling/claude_batch_labeling.py --input data/articles.csv --output data/labeled.csv

    # 3. 기존 배치 상태 확인
    python scripts/labeling/claude_batch_labeling.py --check --batch-id msgbatch_xxx

    # 4. 결과 다운로드만
    python scripts/labeling/claude_batch_labeling.py --download --batch-id msgbatch_xxx --output data/labeled.csv

입력 파일 형식:
    - CSV: 'title', 'content' 또는 'text' 컬럼 필요
    - JSON: 'title', 'content' 또는 'summary' 키 필요
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    from anthropic import Anthropic
except ImportError:
    print("Anthropic 패키지가 설치되지 않았습니다.")
    print("설치: pip install anthropic")
    exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# 상세 라벨링 프롬프트 (labeling_prompt.md 기반)
SYSTEM_PROMPT = "당신은 정치 뉴스 분석 전문가입니다. 뉴스 기사의 논조를 정확히 분석하세요."

USER_PROMPT_TEMPLATE = """다음 뉴스 기사를 읽고, 기사의 스탠스를 분류하세요.

제목: {title}
기사 내용: {content}

## 판단 기준

기사의 논조를 판단할 때는 **4가지 요소를 종합적으로 고려**하세요:

### 1. 행위의 성격 (동사 + 목적어)

**긍정적 행위 (옹호):**
- 지원/복구: 예산 복구, 민생 지원, 피해 구제, 취약층 지원
- 추진/실천: 정책 추진, 개혁 실천, 약속 이행, 협력 요청
- 성과: 최초 달성, 성공적 진행, 효과적 대응, 신속한 조치
- 예: "예산 복구 지시", "민생 지원 추진", "개혁 약속 이행"

**부정적 행위 (비판):**
- 탄압/억압: 언론 탄압, 권한 남용, 직권 남용, 사찰
- 불법/의혹: 사법농단, 범죄 의혹, 불법 행위, 규정 위반
- 회피/거부: 소환 불응, 수사 거부, 책임 회피
- 인사 문제: 보좌진 갈아치움, 인사 전횡
- 예: "언론 탄압", "수사 거부", "직권 남용 의혹"

### 2. 중립 판단 기준

**중립으로 분류:**
- 단순 사실 전달 (일정, 발표 내용 등)
- 긍정/부정 판단 없이 객관적 보도
- 양측 입장을 균형있게 전달

## 분류

위 기준에 따라 기사의 스탠스를 다음 중 하나로 분류하세요:
0: 옹호
1: 중립
2: 비판

반드시 숫자(0, 1, 2) 하나만 출력하세요."""


def load_data(input_path: str) -> list[dict]:
    """입력 파일 로드 (CSV 또는 JSON)"""
    path = Path(input_path)

    if path.suffix.lower() == '.csv':
        df = pd.read_csv(input_path, encoding='utf-8-sig')
        articles = df.to_dict('records')
    elif path.suffix.lower() == '.json':
        with open(input_path, 'r', encoding='utf-8') as f:
            articles = json.load(f)
    elif path.suffix.lower() == '.jsonl':
        articles = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                articles.append(json.loads(line))
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {path.suffix}")

    return articles


def get_content(article: dict) -> str:
    """기사 본문 추출"""
    # 다양한 키 이름 지원
    for key in ['content', 'text', 'summary', 'body', 'article']:
        if key in article and article[key]:
            return article[key]
    return ''


def create_batch_file(articles: list[dict], output_path: str, model: str = "claude-haiku-4-5") -> str:
    """Claude Batch API용 JSONL 파일 생성"""
    print(f"\n{'='*60}")
    print("Claude Batch 입력 파일 생성")
    print(f"{'='*60}\n")

    print(f"총 기사 수: {len(articles):,}개")
    print(f"모델: {model}")

    batch_requests = []

    for idx, article in enumerate(articles):
        title = article.get('title', '')
        content = get_content(article)

        if not content:
            print(f"  [경고] {idx}번째 기사에 본문이 없습니다.")
            continue

        user_prompt = USER_PROMPT_TEMPLATE.format(title=title, content=content)

        request = {
            "custom_id": f"article-{idx}",
            "params": {
                "model": model,
                "max_tokens": 10,
                "temperature": 0,
                "system": SYSTEM_PROMPT,
                "messages": [
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ]
            }
        }

        batch_requests.append(request)

        if (idx + 1) % 2000 == 0:
            print(f"  -> {idx + 1:,}개 요청 생성됨...")

    print(f"  -> 총 {len(batch_requests):,}개 요청 생성 완료\n")

    # JSONL 파일로 저장
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for request in batch_requests:
            f.write(json.dumps(request, ensure_ascii=False) + '\n')

    file_size = Path(output_path).stat().st_size
    file_size_mb = file_size / (1024 * 1024)

    print(f"배치 파일 저장: {output_path}")
    print(f"파일 크기: {file_size_mb:.2f} MB")

    # 제한 확인
    if len(batch_requests) > 100000:
        print("\n[경고] 최대 요청 수(100,000개)를 초과했습니다. 파일을 분할하세요.")
    if file_size_mb > 256:
        print("\n[경고] 최대 파일 크기(256MB)를 초과했습니다. 파일을 분할하세요.")

    return output_path


def submit_batch(client: Anthropic, batch_file: str) -> str:
    """배치 제출"""
    print(f"\n{'='*60}")
    print("Claude Batch 제출")
    print(f"{'='*60}\n")

    print(f"입력 파일: {batch_file}")

    with open(batch_file, 'r', encoding='utf-8') as f:
        requests = [json.loads(line) for line in f]

    print(f"총 요청 수: {len(requests):,}개")

    print("\n배치 제출 중...")

    try:
        batch = client.messages.batches.create(requests=requests)

        print(f"\n배치 제출 성공!")
        print(f"Batch ID: {batch.id}")
        print(f"상태: {batch.processing_status}")

        return batch.id

    except Exception as e:
        print(f"\n배치 제출 실패: {e}")
        return None


def check_status(client: Anthropic, batch_id: str):
    """배치 상태 확인"""
    print(f"\n{'='*60}")
    print("배치 상태 확인")
    print(f"{'='*60}\n")

    try:
        batch = client.messages.batches.retrieve(batch_id)

        print(f"Batch ID: {batch.id}")
        print(f"처리 상태: {batch.processing_status}")
        print(f"생성 시각: {batch.created_at}")

        if hasattr(batch, 'request_counts'):
            counts = batch.request_counts
            total = counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired
            print(f"\n요청 통계 (총 {total:,}개):")
            print(f"  - 처리 중: {counts.processing:,}")
            print(f"  - 성공: {counts.succeeded:,}")
            print(f"  - 실패: {counts.errored:,}")
            print(f"  - 취소됨: {counts.canceled:,}")
            print(f"  - 만료됨: {counts.expired:,}")

            if total > 0:
                completed = counts.succeeded + counts.errored + counts.canceled + counts.expired
                progress = (completed / total) * 100
                print(f"\n진행률: {progress:.1f}%")

        return batch

    except Exception as e:
        print(f"\n상태 확인 실패: {e}")
        return None


def wait_for_completion(client: Anthropic, batch_id: str, check_interval: int = 60):
    """배치 완료 대기"""
    print(f"\n{'='*60}")
    print("배치 완료 대기")
    print(f"{'='*60}\n")

    print(f"Batch ID: {batch_id}")
    print(f"확인 간격: {check_interval}초\n")

    start_time = time.time()
    check_count = 0

    while True:
        check_count += 1
        elapsed = time.time() - start_time
        elapsed_min = int(elapsed / 60)

        print(f"[{check_count}회 확인] 경과 시간: {elapsed_min}분")

        try:
            batch = client.messages.batches.retrieve(batch_id)

            print(f"  상태: {batch.processing_status}")

            if hasattr(batch, 'request_counts'):
                counts = batch.request_counts
                total = counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired
                completed = counts.succeeded + counts.errored + counts.canceled + counts.expired

                if total > 0:
                    progress = (completed / total) * 100
                    print(f"  진행률: {completed:,}/{total:,} ({progress:.1f}%)")

            if batch.processing_status == "ended":
                print(f"\n배치 처리 완료! (총 {elapsed_min}분 소요)")
                return batch

            print(f"  다음 확인까지 {check_interval}초 대기...\n")
            time.sleep(check_interval)

        except Exception as e:
            print(f"  오류: {e}")
            print(f"  {check_interval}초 후 재시도...\n")
            time.sleep(check_interval)


def download_results(client: Anthropic, batch_id: str, original_articles: list[dict], output_path: str):
    """배치 결과 다운로드 및 저장"""
    print(f"\n{'='*60}")
    print("배치 결과 다운로드")
    print(f"{'='*60}\n")

    try:
        batch = client.messages.batches.retrieve(batch_id)

        if batch.processing_status != "ended":
            print(f"배치가 아직 완료되지 않았습니다.")
            print(f"현재 상태: {batch.processing_status}")
            return False

        print("결과 다운로드 중...")

        results = {}
        success_count = 0
        error_count = 0

        for result in client.messages.batches.results(batch_id):
            custom_id = result.custom_id
            idx = int(custom_id.split("-")[1])

            try:
                if result.result.type == "succeeded":
                    label_text = result.result.message.content[0].text.strip()
                    # 숫자만 추출
                    label = None
                    for char in label_text:
                        if char in '012':
                            label = int(char)
                            break
                    results[idx] = label
                    success_count += 1
                else:
                    results[idx] = None
                    error_count += 1
                    print(f"  [오류] {custom_id}: {result.result.type}")
            except Exception as e:
                results[idx] = None
                error_count += 1
                print(f"  [파싱 오류] {custom_id}: {e}")

        print(f"\n결과 통계:")
        print(f"  - 성공: {success_count:,}개")
        print(f"  - 실패: {error_count:,}개")

        # 원본 데이터에 라벨 추가
        labeled_articles = []
        for idx, article in enumerate(original_articles):
            article_copy = article.copy()
            article_copy['label'] = results.get(idx)
            labeled_articles.append(article_copy)

        # 저장
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        output_ext = Path(output_path).suffix.lower()

        if output_ext == '.csv':
            df = pd.DataFrame(labeled_articles)
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
        elif output_ext == '.json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(labeled_articles, f, ensure_ascii=False, indent=2)
        elif output_ext == '.jsonl':
            with open(output_path, 'w', encoding='utf-8') as f:
                for article in labeled_articles:
                    f.write(json.dumps(article, ensure_ascii=False) + '\n')

        print(f"\n결과 저장: {output_path}")

        # 라벨 분포 출력
        label_counts = {0: 0, 1: 0, 2: 0, None: 0}
        for label in results.values():
            label_counts[label] = label_counts.get(label, 0) + 1

        print(f"\n라벨 분포:")
        print(f"  - 옹호 (0): {label_counts[0]:,}개")
        print(f"  - 중립 (1): {label_counts[1]:,}개")
        print(f"  - 비판 (2): {label_counts[2]:,}개")
        if label_counts[None] > 0:
            print(f"  - 실패: {label_counts[None]:,}개")

        return True

    except Exception as e:
        print(f"\n결과 다운로드 실패: {e}")
        return False


def save_batch_info(batch_id: str, info_path: str, num_articles: int):
    """배치 정보 저장"""
    batch_info = {
        "batch_id": batch_id,
        "submitted_at": datetime.now().isoformat(),
        "num_articles": num_articles,
        "status": "submitted"
    }

    Path(info_path).parent.mkdir(parents=True, exist_ok=True)

    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(batch_info, f, ensure_ascii=False, indent=2)

    print(f"배치 정보 저장: {info_path}")


def main():
    parser = argparse.ArgumentParser(description="Claude Batch API를 사용한 뉴스 기사 스탠스 라벨링")
    parser.add_argument("--input", help="입력 파일 경로 (CSV, JSON, JSONL)")
    parser.add_argument("--output", help="출력 파일 경로 (CSV, JSON, JSONL)")
    parser.add_argument("--batch-file", default="data/batch_results/claude/batch_input.jsonl",
                        help="배치 입력 파일 경로")
    parser.add_argument("--model", default="claude-haiku-4-5",
                        help="사용할 모델 (기본: claude-haiku-4-5)")
    parser.add_argument("--create-only", action="store_true",
                        help="배치 파일 생성만 수행")
    parser.add_argument("--check", action="store_true",
                        help="배치 상태 확인")
    parser.add_argument("--download", action="store_true",
                        help="결과 다운로드만 수행")
    parser.add_argument("--batch-id", help="배치 ID (check/download 모드)")
    parser.add_argument("--check-interval", type=int, default=60,
                        help="상태 확인 간격 (초, 기본: 60)")
    args = parser.parse_args()

    # API 키 확인
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key and not args.create_only:
        print("\nANTHROPIC_API_KEY 환경 변수가 설정되지 않았습니다.")
        print("\n설정 방법:")
        print("  Windows: set ANTHROPIC_API_KEY=your-api-key")
        print("  Linux/Mac: export ANTHROPIC_API_KEY=your-api-key")
        print("  또는 .env 파일에 ANTHROPIC_API_KEY=your-api-key 추가")
        return

    client = None
    if api_key:
        client = Anthropic(api_key=api_key)

    # 모드별 처리
    if args.check:
        # 상태 확인만
        if not args.batch_id:
            print("--batch-id가 필요합니다.")
            return
        check_status(client, args.batch_id)
        return

    if args.download:
        # 다운로드만
        if not args.batch_id:
            print("--batch-id가 필요합니다.")
            return
        if not args.input or not args.output:
            print("--input과 --output이 필요합니다.")
            return
        articles = load_data(args.input)
        download_results(client, args.batch_id, articles, args.output)
        return

    # 일반 모드 (생성 또는 전체 프로세스)
    if not args.input:
        print("--input이 필요합니다.")
        return

    # 데이터 로드
    print(f"\n데이터 로드 중: {args.input}")
    articles = load_data(args.input)
    print(f"총 {len(articles):,}개 기사 로드됨")

    # 배치 파일 생성
    batch_file = create_batch_file(articles, args.batch_file, args.model)

    if args.create_only:
        print(f"\n배치 파일 생성 완료!")
        print(f"\n다음 단계:")
        print(f"  python scripts/labeling/claude_batch_labeling.py \\")
        print(f"    --input {args.input} \\")
        print(f"    --output {args.output or 'data/labeled.csv'} \\")
        print(f"    --batch-file {batch_file}")
        return

    if not args.output:
        print("--output이 필요합니다.")
        return

    # 전체 프로세스
    print("\n" + "="*60)
    print("전체 프로세스 시작")
    print("="*60)

    # 1. 배치 제출
    batch_id = submit_batch(client, batch_file)
    if not batch_id:
        return

    # 배치 정보 저장
    info_path = str(Path(args.batch_file).parent / "batch_info.json")
    save_batch_info(batch_id, info_path, len(articles))

    # 2. 완료 대기
    wait_for_completion(client, batch_id, args.check_interval)

    # 3. 결과 다운로드
    download_results(client, batch_id, articles, args.output)

    print(f"\n{'='*60}")
    print("전체 프로세스 완료!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
