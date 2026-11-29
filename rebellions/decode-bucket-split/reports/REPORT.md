# Qwen3 디코드 버킷 분할

RBLN-CA22 한 장에서 Qwen3-1.7B BF16과 Qwen3-4B BF16을 비교했다.
두 모델의 컴파일 버킷은 `[1, 2, 32, 64]`이고, 최대 시퀀스 길이는 각각
1024와 512다. 배치 33과 34에서 패딩한 단일 64 버킷과 두 버킷 분할을 비교한다.

- 배치 33은 `32 → 1`, 배치 34는 `32 → 2` 순서로 호출한다.
- 순차 분할은 각 버킷의 완료 후 다음 버킷을 호출한다. 비동기 분할은 두 버킷을 제출한 뒤 결과를 기다린다.
- 모든 모드에서 요청당 입력 128토큰과 모델별 teacher-forced 디코드 길이(1.7B 896스텝, 4B 384스텝)을 사용했다.
  Prefill과 라운드별 첫 4스텝을 집계에서 제외했다. 3라운드로 모드당 각각 2,676개와 1,140개 표본을 집계한다.
- KV 캐시는 실제 요청용 64블록과 패딩용 더미 블록 1개를 사용한다.
  eager attention 구성에서 블록당 토큰 수는 모델별 최대 시퀀스 길이와 같다.

## 측정 결과

단위는 디코드 스텝당 중앙값 / p95(ms)다.

| 모델 | 입력 + 디코드 | 배치 | 단일 64 | 순차 분할 | 비동기 분할 | 비동기 중앙값 변화 | 원본 |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B | 128 + 896 | 33 | 71.04 / 79.19 | 64.89 / 78.20 | 63.92 / 77.87 | -10.0% | [JSON](../data/results/qwen3_1_7b_s1024_batch33.json) |
| Qwen3-1.7B | 128 + 896 | 34 | 71.48 / 80.19 | 66.09 / 79.41 | 63.90 / 78.79 | -10.6% | [JSON](../data/results/qwen3_1_7b_s1024_batch34.json) |
| Qwen3-4B | 128 + 384 | 33 | 128.57 / 136.98 | 109.17 / 120.51 | 108.20 / 121.67 | -15.8% | [JSON](../data/results/qwen3_4b_s512_batch33.json) |
| Qwen3-4B | 128 + 384 | 34 | 128.97 / 137.25 | 110.47 / 124.55 | 108.03 / 121.70 | -16.2% | [JSON](../data/results/qwen3_4b_s512_batch34.json) |

단일 64 대비 top-1 토큰 일치 횟수 및 logits 허용 오차 검사 결과다. 순차 / 비동기 순서로 표시한다.

| 모델 | 배치 | Top-1 일치 | Logits 허용 오차 | 순차·비동기 logits 비트 단위 비교 |
|---|---:|---|---|---|
| Qwen3-1.7B | 33 | 88,704/88,704 / 88,704/88,704 | 실패 / 실패 | 일치 |
| Qwen3-1.7B | 34 | 91,392/91,392 / 91,392/91,392 | 통과 / 통과 | 일치 |
| Qwen3-4B | 33 | 38,010/38,016 / 38,010/38,016 | 실패 / 실패 | 일치 |
| Qwen3-4B | 34 | 39,162/39,168 / 39,162/39,168 | 실패 / 실패 | 일치 |

## 재현

기준 커밋은 `467a5602023bb39cbec13d552e02dd5f998f214c` (v0.10.1)이며
vLLM 0.13.0, optimum-rbln과 rebel-compiler 0.10.1을 사용했다.
기준 커밋을 체크아웃한 저장소 루트에서 실행한다.

```bash
# ARCHIVE는 decode-bucket-split 실험 루트의 절대 경로다.
git apply "$ARCHIVE/patches/v0.10.1-split-decode.patch"

# SOURCE는 모델 가중치의 로컬 경로, ARTIFACTS는 비어 있는 출력 경로다.
# SEQ_LEN은 Qwen3-1.7B에서 1024, Qwen3-4B에서 512다.
PYTHONPATH=. python "$ARCHIVE/scripts/compile_qwen3_split.py" \
  --source "$SOURCE" --output "$ARTIFACTS" --max-seq-len "$SEQ_LEN" --buckets 1 2 32 64

for batch in 33 34; do
  PYTHONPATH=. python "$ARCHIVE/scripts/compare_qwen3_decode.py" \
    --artifacts "$ARTIFACTS" --tokenizer "$ARTIFACTS" --batch "$batch" \
    --context 128 --steps "$((SEQ_LEN - 128))" --warmup 4 --rounds 3
done
```
