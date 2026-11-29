# Qwen3 디코드 버킷 분할 실험

RBLN-CA22 한 장에서 Qwen3-1.7B와 Qwen3-4B의 단일 버킷, 순차 분할, 비동기 분할을 비교했습니다.
측정 결과와 재현 명령은 [실험 보고서](reports/REPORT.md)에 있습니다.

## 기준 PR과 코드

[hello-npu/vllm-rbln PR #2](https://github.com/hello-npu/vllm-rbln/pull/2)는 순차 분할을 구현합니다.
[실험 재현용 패치](patches/v0.10.1-split-decode.patch)는 측정 당시 기준 커밋
`467a5602023bb39cbec13d552e02dd5f998f214c` (v0.10.1)에 적용합니다.
비동기 제출은 벤치마크 스크립트에서 실행합니다.

## 포함된 파일

| 폴더 | 용도 |
|---|---|
| [reports/](reports/) | 최종 수치, 출력 검증 결과, 재현 명령 |
| [data/results/](data/results/) | 모델과 배치별 원본 측정 JSON |
| [scripts/](scripts/) | 모델 컴파일, 비동기 어댑터, 벤치마크 |
| [patches/](patches/) | v0.10.1에 적용하는 순차 분할 구현 패치 |
