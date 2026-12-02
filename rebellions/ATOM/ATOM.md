# ATOM+와 ATOM Max 백서

## 카드 사양

| 항목 | ATOM+ | ATOM Max |
| --- | --- | --- |
| 모델 | RBLN-CA22 | RBLN-CA25 |
| 제조 공정 | 삼성 5 nm | 삼성 5 nm (ATOM SoC 기준) |
| 카드당 ATOM SoC | 1개 | 4개 |
| FP16 최대 연산량 | 32 TFLOPS | 128 TFLOPS |
| INT8 최대 연산량 | 128 TOPS | 512 TOPS |
| INT4 최대 연산량 | 256 TOPS | 1,024 TOPS |
| 온칩 SRAM | 64 MB | 칩당 64 MB (카드 합계 256 MB) |
| GDDR6 용량 | 16 GB | 64 GB (칩당 16 GB) |
| GDDR6 대역폭 | 256 GB/s | 합계 1,024 GB/s (칩당 256 GB/s) |
| 카드 최대 소비전력 | 85 W | 350 W |
| 호스트 인터페이스 | PCIe Gen5 x16 (64 GB/s) | PCIe Gen5 x16 (64 GB/s) |
| 폼팩터 | FHFL 싱글 슬롯 | FHFL 듀얼 슬롯 |
| 냉각 | 패시브 공랭 | 패시브 공랭 |

ATOM 백서 표 1의 RBLN-CA12는 TDP가 60–130 W로 기재된 카드다. 위 표의 전력은 각 카드의 공식 제품 페이지에 표시된 최대 소비전력이다. ATOM Max의 메모리 용량과 대역폭은 카드 내 네 칩의 합계다. [CA22 공식 사양][plus] · [ATOM Max 공식 사양][max] · [Rebellions SDK 모델명][sdk] · [카드별 칩 구성][rsd] · [ATOM SoC 사양][spec] · [CA12 사양표][ca12] · [ATOM Max 백서][maxpaper]

## Figure 1. ATOM SoC 구조

![Figure 1. 두 Neural Engine 클러스터와 System NoC를 포함한 ATOM SoC 구조](figures/atom-figure-1.png)

ATOM SoC에는 Neural Engine 네 개를 묶은 클러스터가 두 개 있다. System NoC는 클러스터, Task DMA, L2 Shared Memory, GDDR6 컨트롤러, Command Processor 등의 칩 내부 구성 요소를 연결한다. [ATOM 백서 6쪽][fig1]

## Figure 2. Neural Engine과 Task Manager

![Figure 2. Neural Engine의 Compute Units, Task Manager, Neural DMA, L0 Scratch Pad](figures/atom-figure-2.png)

각 Neural Engine은 Compute Units, Neural DMA, 4 MB L0 Scratch Pad, Task Manager를 갖는다. **Task Manager**는 작업 큐, 동기화 제어, 우선순위 제어를 갖춘 하드웨어 블록이다. 런타임에 엔진 가까이에서 선행 작업의 완료 여부를 확인하고 실행 가능한 연산 및 DMA 작업의 순서를 조정한다. [ATOM 백서 7쪽][fig23]

**Command Processor**는 칩 전체의 작업 수준 의존성을 조정한다. Task Manager는 L1·L2 동기화 경로를 통해 엔진 간 또는 DMA와의 로컬 의존성을 처리한다. 예를 들어 한 엔진이 연산하는 동안, 그 결과를 기다릴 필요가 없는 다른 엔진의 DMA 작업은 각 단계에서 Command Processor의 확인을 기다리지 않고 진행할 수 있다. [ATOM 백서 8–9쪽][fig4]

## Figure 3. 메모리 계층

![Figure 3. L0 Scratch Pad, L1 Neural Cache, L2 Shared Memory, 외부 GDDR6의 연결](figures/atom-figure-3.png)

엔진마다 4 MB의 **L0 Scratch Pad**가 있으며, 백서는 로컬 SRAM 접근 대역폭을 최대 8 TB/s로 제시한다. 클러스터의 **L1 Neural Cache**는 엔진 가까이에 위치한다. 칩 전체에서 공유하는 **L2 Shared Memory**는 32 MB SRAM으로, 랭크·뱅크 그룹·뱅크 단위 인터리빙을 사용해 접근을 분산한다. 외부 **GDDR6**는 ATOM 칩당 16 GB다. [ATOM 백서 7쪽][fig23]

## Figure 4. L0–L4 동기화 경로

![Figure 4. Neural Engine 내부부터 Command Processor와 DMA까지의 동기화 경로](figures/atom-figure-4.png)

| 경로 | 연결 범위 | 역할 |
| --- | --- | --- |
| L0 Intra-Core Sync | 한 Neural Engine 내부 | 엔진 내부의 명령 의존성에 따라 실행 순서를 맞춘다. |
| L1 Sync Bus | 같은 클러스터 내 Neural Engine ↔ Neural Engine | Task Manager를 통해 서로 다른 엔진 사이의 명령 수준 의존성을 처리한다. |
| L2 Sync Bus | Neural Engine 클러스터 ↔ Task DMA (TDMA) | 클러스터의 연산과 Task DMA 전송 사이의 선후 관계를 맞춘다. 예를 들어 전송 완료 후 입력을 사용하는 연산을 진행할 수 있다. |
| L3 Sync Bus | Task DMA ↔ Command Processor | Command Processor가 칩 전체의 작업 순서를 조정할 때 Task DMA 전송과 관련된 의존성을 확인한다. |
| L4 Sync Bus | Host DMA (HDMA) ↔ Command Processor | Command Processor가 호스트와 장치 사이의 전송에 의존하는 작업을 조정한다. |

DMA와 NoC가 데이터를 옮기고, 동기화 경로는 후속 명령이나 작업이 진행할 수 있는 시점을 조정한다. Figure 4의 범례는 L3와 L4를 하나의 색으로 묶어 표시하며, 백서 본문은 Task DMA 쪽을 L3, Host DMA 쪽을 L4로 명시한다. [ATOM 백서 8쪽][fig4]

[plus]: https://rebellions.ai/rebellions-product/rbln-ca22/
[max]: https://rebellions.ai/rebellions-product/atom-max/
[sdk]: https://rebellions.ai/developers/
[rsd]: https://docs.rbln.ai/latest/software/optimum/index.html
[ca12]: ATOMgenAI_white-paper.pdf#page=5
[spec]: ATOMgenAI_white-paper.pdf#page=4
[maxpaper]: White-Paper_Issue5_ATOM-Max_v1.0.pdf
[fig1]: ATOMgenAI_white-paper.pdf#page=6
[fig23]: ATOMgenAI_white-paper.pdf#page=7
[fig4]: ATOMgenAI_white-paper.pdf#page=8
