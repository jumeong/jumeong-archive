# torch-rbln: PyTorch의 out-of-tree 백엔드

## out-of-tree란
- in-tree는 하드웨어 지원 코드가 PyTorch 저장소 안에 들어 있는 방식입니다. CPU와 CUDA가 여기에 해당합니다.
- out-of-tree는 PyTorch 저장소 밖에서 별도 패키지(`torch-rbln`)로 만들고, PyTorch가 제공하는 확장 지점으로 연결하는 방식입니다. PyTorch를 포크하거나 재빌드할 필요가 없습니다.
- `torch-rbln`을 설치하면 out-of-tree extension으로 자동 로드되므로, `import torch`만 하면 됩니다. `import torch_rbln`을 별도로 할 필요가 없습니다.
- 문서는 out-of-tree를 따로 정의하지 않습니다. PrivateUse1을 "out-of-tree 백엔드를 위해 예약한 디스패치 키"라고 설명하는 대목에서 의미를 추론한 것입니다.

## 주요 특징
- **PyTorch 네이티브 경험**: 기존 PyTorch 코드에서 디바이스만 `"rbln"`으로 변경하면 됩니다.
- **Eager 모드 지원**: 연산별 JIT 컴파일로 즉시 실행합니다.
- **torch.compile 지원**: 그래프 단위 최적화 컴파일을 수행합니다.
- **비동기 실행**: 호스트-디바이스 간 비동기 연산 처리를 지원합니다.

## 동작 방식
1. `torch.add` 같은 호출이 ATen 연산자(`aten::add`)로 변환됩니다.
2. Dispatcher가 텐서의 디바이스를 보고 백엔드를 고릅니다. `rbln` 디바이스 텐서는 **PrivateUse1** 키를 통해 RBLN 경로로 넘어갑니다.
3. 연산은 RBLN Compiler(`rebel-compiler`)가 컴파일하고 실행하며, 그 아래에서 RBLN Driver가 하드웨어를 제어합니다.

## 실행 방식

### Eager 모드
Eager 모드는 PyTorch의 기본 실행 방식으로, 각 연산이 호출되는 즉시 실행됩니다.

```python
import torch

device = "rbln"

a = torch.arange(64, dtype=torch.float16, device=device)
b = torch.ones(64, dtype=torch.float16, device=device)

c = a + b
print(c.device, c.dtype, c[:4].cpu())  # expect: rbln:0, fp16, [1., 2., 3., 4.]
```

동작 흐름:
1. ATen 연산자 호출 시, 해당 연산의 입력 shape·dtype 등에 대한 컴파일된 바이너리가 캐시에 있는지 확인합니다.
2. 캐시에 없으면 `rebel-compiler`를 통해 **JIT(Just-In-Time) 컴파일**합니다.
3. 컴파일된 바이너리를 캐시에 저장하고 실행합니다.
4. 이후 동일한 shape/dtype 조합으로 호출하면 캐시된 바이너리를 재사용합니다.

> 첫 번째 실행은 컴파일 오버헤드로 느릴 수 있지만, 이후 실행은 캐시된 바이너리를 사용하므로 빠릅니다.

### `torch.compile` 모드
`torch.compile`을 사용하면 여러 연산을 **하나의 그래프로 캡처**하여 한꺼번에 컴파일합니다.

```python
import torch


def compute(x, y):
    return torch.relu(x + y)


x = torch.randn(128, 128, dtype=torch.float16, device="rbln:0")
y = torch.randn_like(x)
compiled_compute = torch.compile(compute, backend="rbln", dynamic=False)

with torch.inference_mode():
    first_result = compiled_compute(x, y)  # 이 입력 shape로 컴파일
    next_result = compiled_compute(x, y)  # 같은 입력 프로파일: 프로그램 재실행

    smaller_x = torch.randn(64, 128, dtype=x.dtype, device=x.device)
    smaller_y = torch.randn_like(smaller_x)
    smaller_result = compiled_compute(smaller_x, smaller_y)  # 새 shape: 다시 컴파일
```

그래프 컴파일 흐름:
1. TorchDynamo가 Python 코드를 추적하여 FX 그래프를 생성합니다.
2. `rbln` 백엔드가 FX 그래프를 받아 `rebel-compiler`로 전달합니다.
3. `rebel-compiler`가 그래프 전체를 최적화(연산 융합 등)하고 컴파일합니다.
4. 컴파일된 바이너리를 실행합니다.

> 성능이 중요한 프로덕션 코드에서는 `torch.compile`을 사용하여 그래프 단위 최적화의 이점을 얻을 수 있습니다.

### 실행 모드 비교

| 실행 모드 | 컴파일 단위 | 최적화 | 첫 실행 오버헤드 | 적합한 용도 |
|-----------|-------------|--------|-----------------|-------------|
| Eager | 연산자별 | 없음 | 연산별 | 프로토타이핑, 디버깅 |
| `torch.compile` | 그래프 전체 | 연산 융합 등 | 그래프별 | 프로덕션 추론 |
| 네이티브 | 컴파일 없음 | 해당 없음 | 없음 | 텐서 조작, 데이터 이동 |

### 네이티브 연산
일부 연산은 컴파일러를 거치지 않고 **C++ 네이티브 구현**으로 직접 실행됩니다:

- **데이터 이동**: `copy_`, `to`, `contiguous`
- **뷰 연산**: `view`, `reshape`, `transpose`, `permute`, `expand`, `slice`, `select`
- **결합/분할**: `cat`, `stack`, `split`, `chunk`
- **메모리 관련**: `empty`, `zeros`, `ones`, `full`, `clone`

이 연산들은 컴파일 오버헤드 없이 바로 실행되므로, 텐서 조작에 자유롭게 사용할 수 있습니다.


## 사용자 관점

### 빠른 시작
```python
import torch

x = torch.randn(4, 4, device="rbln")
y = torch.randn(4, 4, device="rbln")
z = x + y
print(z)
```

### 모델 실행
기존 PyTorch 모델을 RBLN NPU에서 실행하는 예시:

```python
import torch
import torchvision.models as models

model = models.resnet18(pretrained=True).eval().to("rbln")
input_tensor = torch.randn(1, 3, 224, 224, device="rbln")

with torch.no_grad():
    output = model(input_tensor)
```

### 멀티 디바이스
여러 개의 RBLN NPU 디바이스를 사용할 수 있습니다:

```python
x = torch.randn(4, 4, device="rbln:0")  # 첫 번째 디바이스
y = torch.randn(4, 4, device="rbln:1")  # 두 번째 디바이스

# 디바이스 간 데이터 이동
y_on_0 = y.to("rbln:0")
z = x + y_on_0
```

### 혼합 디바이스 연산
RBLN 텐서와 CPU 텐서 간 연산은 자동으로 처리되지 않습니다. 명시적으로 디바이스를 맞춰야 합니다:

```python
x_rbln = torch.randn(4, 4, device="rbln")
y_cpu = torch.randn(4, 4)

# 오류: 다른 디바이스의 텐서 간 연산
# z = x_rbln + y_cpu  # RuntimeError

# 올바른 방법: 같은 디바이스로 이동 후 연산
y_rbln = y_cpu.to("rbln")
z = x_rbln + y_rbln
```

## 요약
torch-rbln은 PyTorch에 RBLN NPU라는 새 디바이스를 추가하는 계층입니다.