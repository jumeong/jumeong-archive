# torch-rbln: PyTorch의 out-of-tree 백엔드

## out-of-tree란
- in-tree는 하드웨어 지원 코드가 PyTorch 저장소 안에 들어 있는 방식입니다. CPU와 CUDA가 여기에 해당합니다.
- out-of-tree는 PyTorch 저장소 밖에서 별도 패키지(`torch-rbln`)로 만들고, PyTorch가 제공하는 확장 지점으로 연결하는 방식입니다. PyTorch를 포크하거나 재빌드할 필요가 없습니다.
- 문서는 out-of-tree를 따로 정의하지 않습니다. PrivateUse1을 "out-of-tree 백엔드를 위해 예약한 디스패치 키"라고 설명하는 대목에서 의미를 추론한 것입니다.

## 동작 방식
1. `torch.add` 같은 호출이 ATen 연산자(`aten::add`)로 변환됩니다.
2. Dispatcher가 텐서의 디바이스를 보고 백엔드를 고릅니다. `rbln` 디바이스 텐서는 **PrivateUse1** 키를 통해 RBLN 경로로 넘어갑니다.
3. 연산은 RBLN Compiler(`rebel-compiler`)가 컴파일하고 실행하며, 그 아래에서 RBLN Driver가 하드웨어를 제어합니다.

## 사용자 관점
- `tensor.to("rbln")`, `torch.rbln` 모듈, `torch.compile(backend="rbln")`처럼 PyTorch 문법을 그대로 씁니다.
- eager 모드에서는 연산자 단위로 컴파일하고 결과를 캐시합니다. `torch.compile`로 캡처한 그래프는 그래프 전체를 컴파일합니다.
- `copy_`, `view`, `cat`처럼 데이터 이동이나 인덱싱만 하는 연산은 컴파일러를 거치지 않고 C++ 네이티브 구현으로 실행됩니다.
- 현재 베타 단계라서 API가 바뀔 수 있고, 지원 연산도 제한적입니다.

## 요약
torch-rbln은 PyTorch에 RBLN NPU라는 새 디바이스를 추가하는 계층입니다.