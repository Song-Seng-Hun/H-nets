# H-Net × Stable GDN-2 — 차기 개선 후보 아이디어 메모 (Backlog)

> **원칙**: 현재 진행 중인 `2L_110M` 본학습은 건드리지 않고 완주. 아래 후보들은 다음 실험 라운드에서 **1개씩 단독 Pilot A/B(50스텝, `WP v7`, `valid`-only `EffRank`)**로 검증 후 `개선 / 차이 없음 / 현재 예산 불명확` 중 하나로 마감. (Codex 리뷰 반영 완료)

## 0. 차기 50스텝 Pilot 최우선 순위 (Codex × Gemini 1·2라운드 합의)
1. **`GDN-2` 학습 가능한 초기 상태 `init_S` (8/10)**: zero-init `nn.Parameter`로 대체 (초기 함수 동일, 시퀀스 시작 1회만 주입). 시작부·후반부 loss 분리 측정.
2. **`Byte-Position RoPE` (8/10)**: 이미 전달 중인 `byte_pos * cum_ratio`만 적용 (패딩·배치 최대 길이 정규화 금지, `V-blend` strict causal 유지).
3. **`UTF-8 문자 내부 진행 상태 임베딩` (8/10, Codex 2R 신규!)**: 현재 바이트까지 읽은 뒤 문자 완성까지 남은 continuation byte 수(`0 / 1 / 2 / 3 / 불명`)를 `5×384 = 1,920` zero-init 임베딩으로 L1 인코더 입력에 추가 (BOS 리셋, 최대 4바이트라 GPU 벡터화 가능, 중앙 병목 우회 없음).
4. **내용 의존형 디청크 `refresh gate` (7/10)**: 새 projection을 zero-init해 기존 `refresh_logit`에서 출발, 경계 위치에서만 인과 적용.
5. **함수 보존형 L1 `Short Conv k=4 → k=6` (7/10)**: `WP v7` Haar 필터(오른쪽 4칸)를 그대로 복사하고 왼쪽 2칸을 0으로 확장 (초기 함수 100% 보존, Haar 충돌 방지).
- *(차순위: detached 경계 confidence `w_conf*(p.detach()-0.5)*inner_valid` [6/10], 다중 시정수 초기화, 청크 내부 오프셋 임베딩 / 점진 확장 `up_proj·down_proj 1.0x` 분리는 NB02 선반영 완료)*

---

## 1. 아키텍처 · 상태 공간(State) 후보
1. **[TOP 1] GDN-2 학습 가능한 초기 상태 `init_S` (SDM, arXiv:2607.07386 힌트)**
   - `PurePyTorchGDN2`의 초기 기억 행렬을 `zeros` 대신 zero-init `nn.Parameter(1, H, dk, dv)`로 전환 (시퀀스 시작에 1회만 적용, 내부 청크 재주입 금지).
   - 비용: `2L_110M` 10층 전체 `+0.6M` (0.5%) + grad/옵티마이저 상태 소폭 증가. 개선 여부는 미검증.
2. **Lattice xLSTM 스타일 분리 게이트 + 정규화 상태 (`c_t / n_t`)**
   - 잊기($f_t$)·쓰기($i_t$) 분리 + 분모 정규화 상태 $n_t$ 추가. (주의: 시작 구간 분모 안정화, 패딩 `f=1/i=0`, `Liquid Δt` 적용 위치, 지수 게이트 overflow 방지까지 설계 필요)
3. **Lattice 음수 고유값 / 2D 복소 회전 전이 (GDN-2 · Mamba-3 힌트)**
   - 양수 감쇠 $(0, 1)$ 한계를 넘어 상태 토글/주기 추적. (주의: 회전은 기존 스칼라 affine scan 재사용 불가, 별도 복소 스캔 필요)
4. **GDN-2 · Lattice 다중 시정수(Multi-Timescale) 저수지 초기화**
   - 감쇠 바이어스를 로그 간격으로 초기화. (주의: `WP v7` 적용 뒤에도 초기화가 덮어씌워지지 않는지 확인 필수)
5. **[장문맥 2048+ 전용] Proteus 점진적 메모리 활성화 (arXiv:2608.16844 힌트)**
   - 문맥 초반 메모리 오염 방지. (주의: **전체 시퀀스 길이를 쓰면 미래 누수!** 반드시 지나온 위치 `pos`만 사용하는 인과 스케줄로 설계)
6. **[후순위/중장기]** Mini-SDM, Mobius/mini-AGI 적응 깊이(`PonderNet`), `Library of Layers (LoL)`
   - Pure PyTorch/6GB에선 gather·scatter·소형 GEMM 병목 주의. 특히 `LoL`은 시퀀스 전체를 보고 경로를 고르면 미래 누수이므로 인과적 설계 검증 선행 필수.

---

## 2. 라우터 · 청킹 효율화 후보
1. **UTF-8 문자 기준 압축률 보정**
   - 한글 위주 텍스트에서 문자당 `0.25`는 바이트당 `~0.083`으로 급격히 낮아짐 → 절감과 품질 손실을 함께 평가해야 함.
2. **배치 내 패딩 낭비 제거 (문장별 비율 제어 / Varlen 패킹)**
   - 문장별 비율 강제는 어려운 문장 가변 할당 장점을 억제할 수 있음. `varlen`은 Attention 마스크 외에 `GDN-2`·`causal conv`·`Lattice`·`V-blend` 전부 샘플 경계 분리 필요.
3. **청크 내부 병렬 요약 풀링 (Boundary-Aware Chunk Pooling)**
   - 반드시 경계 위치에서 **이미 관측한 과거 바이트만** 요약 (청크 시작 위치로 되돌리면 미래 누수!). 기존 L1 인코더 대비 추가 이득 가설 검증 필요.
4. **Meta BLT식 예측 난이도(Entropy) 힌트**
   - 예측 헤드 별도 학습 + 라우터의 entropy 조작 지름길(shortcut) 방지 설계 필요.

5. **[TOP 5, 7/10] L1 바이트층 함수 보존형 `Short Conv` 확장 (`k=4 → k=6`)**
   - 한국어·일본어 국소 바이트 패턴을 더 넓게 처리 (+9,216 params). 단, `WP v7` Haar 초기화가 `kernel_size==4` 전용이므로 반드시 **오른쪽 4칸에 기존 Haar 복사 + 왼쪽 2칸 zero-init**으로 초기 함수 보존 (추론 시 과거 버퍼 5칸).
6. **[6/10] 라우터 경계 점수(`p`) 중앙 LM 전달 (`Detached Boundary Confidence`)**
   - `packed_b`가 아닌 원본 soft `p`를 `indices`로 gather해 **`w_conf * (p.detach() - 0.5)`**로 zero-init 주입 + `inner_valid` 마스킹 필수 (패딩 `-0.5*w_conf` 방지, `p` 조작 루프 차단).
7. **[TOP 3, 8/10, Codex 2R 신규] `UTF-8 문자 내부 진행 상태 임베딩`**
   - 문자 완성까지 남은 continuation byte 수(`0 / 1 / 2 / 3 / 불명`)를 `5×d` zero-init 임베딩으로 L1 인코더 입력에 추가. UTF-8 최대 길이가 4바이트라 Python 루프 없이 직전 3바이트 시프트로 GPU 완전 벡터화 가능 (BOS 리셋, 문두 불완전 바이트는 `불명` 처리).

---

## 3. FFN · MoE · 블록 효율화 후보 (50스텝 단기 검증 부적합, 중장기)
1. **소형 Fine-Grained Shared + Routed MoE (DeepSeekMoE 경량판)**
   - `hidden=1024 + 8×512 = 5120` → 기존 `2752` 대비 **FFN 파라미터 약 1.86배**, 활성 폭 `2048`(-26% FLOPs). 단, Pure PyTorch 소형 전문가 분산 실행은 실속도가 느려질 수 있음.
2. **`Mixture-of-Depths (MoD)` / `Early LayerDrop`**
   - `GDN-2` 상태 이력 보호를 위해 **FFN 서브블록 우선 적용**. `MoD`는 시퀀스 전체 top-k 사용 시 미래 누수 → 인과적 라우팅 필요. `LayerDrop` 속도 이득은 드롭 대상 비중만큼 제한.
3. **`ReLU²` (Squared ReLU) / `Top-K` 활성화 희소화 / `PEER`**
   - 일반 PyTorch `Linear`는 활성값이 0이어도 연산을 생략하지 않음 (`ReLU²`만으로 90% 희소성 미보장). 표현 품질·다국어 간섭 개선 여부 중심으로 검증.

---

## 4. 어텐션 · 장문맥 (RoPE · GQA) 후보
1. **[TOP 2] `Byte-Position RoPE` (실제 바이트 위치 기반 RoPE)**
   - `byte_pos * cum_ratio` 적용 (배치별 위치·패딩 처리, `V-blend` strict causal mask 유지, 패딩/배치 최대 길이 정규화 금지).
2. **`Partial RoPE` / `Hybrid RoPE + NoPE`** — 장문맥 외삽용 (현재 구조 외삽 배수는 미검증).
3. **헤드별 학습 온도 (`Learned QK-Scale`) / 어텐션 `Value Residual`** — 각각 단독 실험.
4. **`Cross-Layer KV Sharing (CLA)` / `MLA-lite`** — 초장문맥 32K+용 (절감률은 우리 구조 미검증).

---

## 5. 디청킹 · 출력부 (`HeadwiseDechunk` · `lm_head`) 후보
1. **[TOP 3] 내용 의존형 디청크 갱신 게이트 (`Content-Dependent Refresh Gate`)**
   - 새 projection zero-init, 경계 위치에서만 인과 적용.
2. **청크 내부 오프셋 임베딩 (`Intra-Chunk Offset Embedding`)**
   - 긴 청크에서 `clamp` vs `modulo` 정책 명시 후 검증.
3. **직전 바이트 직결 잔차 (`Local Bigram Residual`) / `2-Layer Byte Head`**
   - `Local Bigram`은 명시적 바이트 우회 경로(shortcut)라 기존 `skip_dropout` bottleneck 정책과 충돌 가능 → 허용 여부 먼저 결정.

---

## 6. 학습 · Loss · 추론 파이프라인 후보
1. **WSD 감쇠 구간 고품질 데이터 믹스 (`anneal_mix`)** & **WSM 체크포인트 평균 (`merge_checkpoints.py`)** — 각각 별도 실험으로 검증.
2. **문서 경계 리셋 (`BOS` Reset) & 3L 장문맥 조건 (`H-JEPA`, `arXiv:2610.06805` 교훈)** — Attention 외 `GDN-2`·`conv`·`Lattice`·`V-blend`까지 통합 리셋 필요. 또한 3레벨(`3L_150M_384`, 1/12 압축)은 짧은 `seq_len=512`에선 오히려 불리할 수 있으므로 반드시 `seq_len >= 2048` 환경에서 확장·평가.
3. **`Z-Loss`** — 장학습 후반 로짓 드리프트 관측 시 단독 검증.
4. **추론 안전 샘플링 (`min-p`/`top-p` + UTF-8 마스크)** — EOS·최대 길이에서 미완성 멀티바이트 문자 마무리 처리 포함해야 깨짐 0% 보장.
5. **후속 SFT / DPO / 도메인 전환 전용 메모 (사전학습 제외)**
   - `Persistent GDN-2 State` + `MemOps` (Metis, `arXiv:2607.26760`): `S`만 저장하면 `conv`·`Lattice`·`KV`까지 전체 복원은 아님(GDN-2 장기 상태 위주 부분 복원).
   - `⊥Grad` (`arXiv:2501.04697`), `ANNA` 활성화 노이즈, `Shrink & Perturb`, `KLE` (`arXiv:2405.20233`).

---

## 7. 이미 기각된 아이디어 (재시도 금지)
- `MTP`, `JEPA`, `STP`, `mHC`, `Multi-Head Router`, `Head-wise Skip Gate`, `Loom Attention`
- `Lattice v2` (무거운 conv / 멀티스케일 / 출력 alpha 게이트), `GDN-2 Liquid Δt`
- `SwiGLU.w12` 열직교화, `WP v8` 추가 직교화
- `Muon` 직교 행렬 위 이진/Cautious/SNR 요소별 마스크 (직교성 붕괴 `vEffR -3.5%p`), `NeuralGrok` 이중 최적화, 고정 동결(frozen) 저수지 채널

---

## 8. 안티소넷(Claude Sonnet) 구현·아키텍처 관점 아이디어 & 리뷰
> 기준: `hnet_hierarchical.py`, `train_local_l2.py` 읽기 전용 분석 (2026-11-29). GPU 실행 없음, 코드 수정 없음. 줄 번호는 현재 파일 기준.

### 8-1. TOP 5 구현 리뷰 (숨은 함정 위주)

1. **`init_S` — 옵티마이저 그룹과 weight decay 함정**
   - 넣는 곳: `PurePyTorchGDN2.forward_with_v`의 `S = torch.zeros(...)`(L226)를 `S = self.init_S.float().expand(B, -1, -1, -1)`로 바꾸면 된다. 첫 청크 보정 `u_corr = U - W@S`(L229)에도 자동으로 반영되니 WY 수식은 고칠 필요가 없다. 대입만 하고 in-place 연산은 쓰지 않는다.
   - 함정 ①: `build_optimizer`는 `ndim == 2`인 파라미터만 Muon으로 보낸다(L70-75). `(1,H,K,K)`처럼 4D로 두면 자연히 AdamW로 가니 그대로 4D를 유지하는 게 좋다. 2D `(H*K, K)`로 펴 두면 Muon 직교화를 맞는다.
   - 함정 ②: 모든 그룹에 `weight_decay=wd`가 똑같이 들어간다(L89). zero-init 상태가 decay에 계속 0 쪽으로 끌려가면 A/B 결과가 "차이 없음"으로 오염된다. `init_S`는 이름 필터로 wd=0 그룹에 따로 넣을 것.
   - 함정 ③: 패딩은 `vm`으로 `log_alpha=0`, `k=0`이 되므로 S는 "보존"된다. 패킹은 오른쪽 패딩이라 안전하다. 다만 나중에 왼쪽 패딩이나 varlen을 도입하면 init_S가 패딩 구간을 그대로 통과해 실제 시작 위치까지 살아남는다. 지금은 OK이고 메모만 해 둔다.
   - 측정 팁: 시작부 loss를 볼 때는 "앞 64바이트" 같은 바이트 기준보다 **GDN 첫 청크(`chunk_size`) 안 위치**로 자르는 게 init_S 효과를 더 직접 보여 준다.

2. **`Byte-Position RoPE` — 지금은 위치가 Attention까지 안 내려간다**
   - `CentralHybridLM.forward`는 `byte_pos`를 받아 lattice `dt_norm`에만 쓴다. `CausalAttnBlock.forward`(L353) 시그니처에는 `byte_pos`가 없고, `_apply_rope(x, 0)`은 `arange` 1D 위치다(L290-297). 그래서 ① 블록 호출부(L1286/L1304)에 `pos` 전달, ② `_apply_rope`가 `(B, M)` 위치를 받아 `ang = pos[:, None, :, None] * freq` → `(B,1,M,half)`로 broadcast하도록 바꾸기, 이 두 가지가 필요하다. GQA k(Hkv 헤드)도 같은 broadcast로 처리된다.
   - 좋은 소식: `inner_pos`(L1421)는 깊은 레벨에서도 원본 바이트 단위를 유지하고, 패딩 칸은 마지막 유효 위치로 채워 유한값이다. 그래서 `byte_pos * cum_ratio`를 float32로 쓰면 NaN 위험이 없다. **bf16으로 내리지 말 것.** 수천 단위 위치에서 각도가 뭉개진다.
   - ⚠️ 숨은 함정 (V-blend와의 불일치): `vblend`의 key j는 `(1-λ)v_j + λv_{j+1}` 내용을 싣지만 회전은 `pos_j`로만 받는다. `arange`에서는 j→j+1 간격이 항상 1이라 모델이 상수 오프셋으로 학습해 버리지만, 바이트 위치에서는 그 간격이 1~수십 바이트로 **가변**이다. 인과 누수는 없다(query i는 j≤i-1, 즉 v_{≤i}만 본다). 대신 위치 신호에 잡음이 낄 수 있다. A/B에서 효과가 애매하게 나오면 `v_mode="none"` + Byte-RoPE 조합을 대조군으로 한 번 더 돌릴 것을 권한다.
   - 추론 KV 캐시를 만들 때는 키별 `pos`를 같이 저장해야 한다(arange 재계산 불가).

3. **`UTF-8 진행 상태 임베딩` — 벡터화 설계안 (루프 없이 고정 3회 시프트)**
   ```python
   # ids: (B,L) long, vocab 258(256=PAD/BOS, 257=MASK) -> LUT 크기 258 필수 (script_lut와 동일 관례)
   need = NEED_LUT[ids]          # ASCII 0, C2-DF 1, E0-EF 2, F0-F4 3, 그 외(C0,C1,F5-FF,256,257) -1
   cont = (ids >= 0x80) & (ids <= 0xBF)
   run = cont.long()             # 끝에서부터 연속 continuation 길이 (0..4로 clamp)
   c = cont
   for d in (1, 2, 3):           # 정적 3회, Python 시퀀스 루프 아님
       c = c & F.pad(cont, (d, 0), value=False)[:, :L]
       run = run + c.long()
   lead = torch.gather(F.pad(ids, (4, 0), value=256), 1, (torch.arange(L) + 4 - run).expand(B, -1))
   rem = NEED_LUT[lead] - run    # 남은 continuation 수
   state = torch.where((rem >= 0) & (rem <= 3) & (run < 4), rem, 4)  # 4 = 불명
   ```
   - 문두 잘림(문서 중간 crop)은 `lead`가 패딩(256)이 되어 자동으로 `불명` 처리된다. BOS 리셋도 같은 원리로 공짜다.
   - ⚠️ 정직한 기대치: 임베딩 WP v7의 anchor 채널이 이미 "continuation / lead" 클래스를 알고 있다(L1735-1736). L1 GDN conv k=4도 직전 3바이트를 본다. 그래서 이 정보는 이론상 conv로 국소 계산이 가능하고, 이득은 **초반 수렴 가속** 쪽일 가능성이 크다. 50스텝 Pilot 판정에는 오히려 유리한 성질이지만, 장학습 최종 loss 개선까지 기대하진 말자.
   - 진짜 필요한 곳은 출력부일 수 있다 → 8-2의 ② 아이디어 참고 (같은 `state` 텐서를 재사용한다).

4. **내용 의존형 `refresh gate` — 기존 스캔 코드를 그대로 쓸 수 있다**
   - 현재 `gate = b.view(B,L,1,1) * refresh(1,1,H,1)` → `(B,L,H,1)` (L808). 내용 게이트도 `(B,L,H,1)`이면 Hillis-Steele 스캔(L811-821)은 **한 줄도 안 바꿔도** 된다.
   - 권장 형태: `refresh = sigmoid(refresh_logit + self.gate_proj(rms_norm(z_down)).float())`. `gate_proj = Linear(dim, n_heads)`는 **weight·bias 모두 zero-init**(bias는 기존 `refresh_logit`이 맡음). `z_down`은 경계 칸에서 center 출력, 비경계 칸에서 인코더 값이라 스케일이 섞이므로 정규화 후 투영하는 게 안전하다.
   - 주의: `b`가 STE(`b_hard - p.detach() + p`)라서 라우터로 가는 gradient가 `refresh(t)`만큼 위치별로 스케일된다. ratio loss 거동이 바뀔 수 있으니 Pilot에서 `L1_ratio` 곡선을 같이 확인할 것.

5. **L1 Conv `k=4 → 6` — WP v7 Haar가 조용히 꺼지는 함정 ⚠️**
   - `_init_gdn2_block_wp`는 `gdn.conv_v.kernel_size == (4,)`일 때만 Haar를 넣는다(L1626). k=6으로 만들면 **에러 없이 Haar 초기화가 통째로 생략**된다. "오른쪽 4칸 복사"는 별도 코드로 직접 구현해야 하고, 적용 후 `weight[..., 2:]`가 baseline Haar와 bit 단위로 같은지 assert로 확인할 것.
   - 방향 확인: causal 패딩 + `[..., :L]` 슬라이스 구조에서 `weight[..., -1]`이 **현재 시점** 탭이다. 그러니 "오른쪽 4칸 = 기존, 왼쪽 2칸 = 0"이 맞다.
   - 함정 ②: Haar는 `conv_v`의 일부 행에만 들어가고, `conv_q`/`conv_k`/`conv_v` 나머지 행은 PyTorch 기본 init(bound ∝ 1/√fan_in)이다. k=6이면 fan_in이 4→6으로 바뀌어 **초기 분포 자체가 baseline과 달라진다**. 진짜 함수 보존 A/B를 하려면 같은 seed로 k=4 conv를 먼저 만들어 세 conv 모두 오른쪽 4칸에 복사하고, 왼쪽 2칸을 0으로 둘 것.
   - `StageSpec.conv_kernel` 하나가 L1 encoder와 decoder **양쪽**에 들어간다(L1334/L1366). "L1 인코더만"이 의도라면 spec 필드를 enc/dec로 분리해야 한다.

### 8-2. 추가 제안 (구현 친화형 2개)

① **[속도, 함수 100% 동일] `pack_selected_chunks` / `scatter_chunks_back` / `inner_pos` 벡터화** — 6/10
   - 현재 배치 행마다 Python 루프 + `torch.nonzero` + `.item()`(L886-901, L912-915, L1421-1424)을 돈다. 레벨마다 행 수만큼 **GPU→CPU 동기화**가 생긴다. 2L 구조에서는 이게 forward당 최소 `2 × B`회다.
   - 대안: `dest = selected.cumsum(1) - 1`, `max_m = selected.sum(1).max().item()`(동기화 1회), 그다음 `packed = z.new_zeros(B, max_m, D).index_put_((row_idx[sel], dest[sel]), z[sel])`. scatter는 역방향 gather 한 번이면 된다. 빈 행 처리(현재 idx=[0] 강제)와 `inner_pos` 패딩값(마지막 유효 위치)은 그대로 재현한다.
   - 검증이 쉽다: 기존 함수와 출력 **bit-exact 비교** 단위 테스트 1개면 끝나고, loss 실험이 필요 없다. RTX 2060처럼 커널 런치·동기화가 부담인 환경에서 체감 이득이 있을 것으로 본다(실측 전, 미검증).

② **[품질] UTF-8 상태 조건부 출력 로그 사전확률 (`UTF-8 Grammar Logit Prior`)** — 7/10
   - TOP 3에서 계산한 `state`(0/1/2/3/불명)를 **입력이 아니라 `lm_head` 로짓에** 쓴다. `logits += prior_table[state]`, `prior_table = zeros(5, 258)` → **파라미터 1,290개**.
   - 이유: "다음 바이트는 반드시 0x80-0xBF여야 한다"는 정보가 정작 필요한 곳은 출력이다. 입력에 넣은 임베딩은 L1 enc → 라우터/center → dechunk → dec를 거치며 희석되고, skip 경로는 `skip_dropout`의 병목 정책을 받는다. 출력 직결 사전확률은 이 경로를 우회해 같은 정보를 확실히 전달한다.
   - 인과성: 위치 t의 `state`는 입력 ≤t로만 계산되고 t+1을 예측하므로 누수가 없다. Section 6-4(추론 전용 하드 마스크)와 달리 **학습 중에도 쓰이는 soft·학습 가능 bias**라 마스크 버그로 학습이 망가질 위험이 없다.
   - 주의: WP v7의 `lm_head` multilingual byte log-prior(L1868 부근)와 역할이 겹친다. 반드시 zero-init에서 시작할 것. 또 `lm_softcap`이 있으면 prior를 softcap **이전**에 더할지 이후에 더할지 명시해야 한다(이후에 더하면 cap을 넘을 수 있다). TOP 3와 같은 `state`를 공유하니 **TOP 3 단독 → ② 단독 → 둘 다** 순으로 3-arm 비교하면 "입력 vs 출력 중 어디가 유효한가"가 깔끔하게 분리된다.


### 8-3. 안티푸스 2라운드 — 무손실 속도·VRAM 최적화 + 증분 추론 캐시

> 기준: `hnet_hierarchical.py`, `train_local_l1.py`(`NorMuonAdamW` 정의), `train_local_l2.py` 읽기 전용 분석. 실측 없음 → 절감 수치는 전부 **추정**.
> 등급: **[bit 동일]** = 연산 순서도 같음, **[수치 동일]** = 수학적으로 같고 fp32 반올림 수준 차이만 있음(기존 출력과 `max|Δ| < 1e-5` 비교 테스트로 판정).
> 👉 **8-1 보충**: `NorMuonAdamW`의 AdamW 분기는 `p.ndim >= 2`에만 WD를 건다(`train_local_l1.py` L140). 1D 파라미터는 원래 면제지만, **4D `init_S`는 WD를 맞는다**. 8-1 ①의 "이름 필터로 wd=0 분리"가 실제로 필요하다는 게 코드로 확인됐다.

#### A. 무손실 VRAM 절감 (효과 큰 순)

1. **`DepthAttnRes` 레지스터 `expand → cat` 제거** [수치 동일] — VRAM 효과 최대로 추정
   - L481 `rv = reg_vals.view(R,1,1,H,Hd).expand(-1,B,L,-1,-1)` 다음 L484의 `torch.cat([vals, rv])`에서, expand 뷰가 **R×B×L×D fp32 실제 텐서로 물질화**된다. 이어서 L489 `weights.unsqueeze(-1) * vals`가 (n+R)×B×L×D 곱 텐서를 또 만들고 backward용으로 저장한다. R=8이면 레이어마다 상수 때문에 B×L×D 텐서가 8장씩 생긴다.
   - 대안: softmax는 합친 `scores`로 그대로 하고, 출력만 쪼갠다. `out = (w_hist.unsqueeze(-1) * hist).sum(0) + torch.einsum("rblh,rhd->blhd", w_reg, reg_vals.float())`. 레지스터 쪽은 B×L×D 하나로 끝난다.
   - 같은 맥락: 히스토리 쪽 곱도 `torch.einsum("nblh,nblhd->blhd", w_hist, hist)` 하나로 하면 (n,B,L,H,Hd) 중간 곱 텐서가 사라진다.

2. **GDN-2 · 스캔에 activation checkpointing** [bit 동일] — 6GB에서 가장 확실한 레버
   - GDN 코어(L147-234)는 fp32 `(B,H,L,K)` 급 중간값 15개 이상(`exp_pos`, `exp_neg`, `e_pos`, `k_neg`, `q_pos`, `qk_raw`, `qk`, `ek`, `A`, `U`, `W`, `q_scaled`, `k_decay_end`…)을 backward용으로 저장한다. Hillis-Steele 스캔(L556-572, L811-821)은 `log2(L)` 단계마다 `torch.cat`으로 전체 텐서를 새로 만들어 **O(L log L)** 메모리를 쓴다.
   - `torch.utils.checkpoint(..., use_reentrant=False)`를 **바이트 레벨 L1 GDN 블록 + 두 스캔**에 우선 적용하자. 내부에 dropout·scatter가 없어 재계산이 결정적이고, 출력·gradient가 bit 동일이다. 비용은 해당 구간 forward 1회 추가(전체 대략 +20~30%, 추정). 줄어든 VRAM은 배치나 seq_len 확대에 쓰면 된다.
   - 주의: `skip_dropout`이 있는 `HNetStage.forward` 전체를 감싸면 RNG 재생 비용이 든다. **dropout 없는 하위 모듈만** 감쌀 것.

3. **`SIGRegLoss` 대칭 knot 절반화** [수치 동일, 사실상 bit 동일]
   - `t = linspace(-3, 3, 17)`은 0.375 간격이라 정확히 대칭이고, `weights`·`phi_target`도 대칭이다. cos는 짝함수, sin은 홀함수라 `err(-t) = err(t)`가 성립한다. 그리고 t=0은 `err = (1-1)² + 0² = 0`이라 gradient도 없다.
   - 따라서 **t>0인 8개 knot만 계산해 `2*w`를 곱하면 같은 값**이 나온다. `tu`, `cos`, `sin`의 `(N, 256, 17)` fp32 텐서가 `(N, 256, 8)`로 줄어 **-53%**. N(청크 토큰 수)이 큰 L1에서 효과가 크다.

4. **GDN-2 루프 밖 사전 계산 (FLA 스타일 재배치)** [수치 동일]
   - 현재 청크 루프는 청크마다 matmul 4개(L229-232)다. 다음처럼 대수적으로 바꾸면 사전 계산 일부를 **모든 청크에 대해 한 번에 batched**로 돌리고, 루프 안에는 `(K×K)`급 matmul 3개만 남는다.
     - `Q' = q_scaled - qk@W`, `QU = qk@U`
     - `KU = k_decay_endᵀ@U`, `KW = k_decay_endᵀ@W`
     - 루프: `out_c = Q'_c@S + QU_c`; `S = decay_c*S + KU_c - KW_c@S`
   - Python 루프 반복당 커널 수가 줄고, autograd가 청크마다 따로 저장하던 작은 텐서들이 batched 텐서 몇 개로 합쳐진다.
   - 덤 [bit 동일]: `g.exp()` 중복 계산(L217, L221) 1회로 줄이기. `torch.where(mask, x, zeros_like(x))`(L214, L220)를 `x.masked_fill(~mask, 0)`으로 바꾸면 같은 크기의 0 텐서 할당이 사라진다. 마스크와 `eye`는 `register_buffer`로 캐시.
   - 덤 [수치 동일]: `solve_triangular` 2회(L216-217)는 같은 `A`라서 우변을 `cat([v_c, e_c*g.exp()], -1)`로 합쳐 1회로 줄일 수 있다(열끼리 독립이라 수학적으로 동일).

#### B. 무손실 속도 (옵티마이저)

5. **`NorMuonAdamW` AdamW 분기 `torch._foreach_*` 배치화** [bit 동일 가능]
   - 지금은 파라미터마다 Python 루프를 돈다(L93-145). AdamW 그룹에는 RMSNorm·gate·logit·레지스터 같은 **작은 1D 텐서가 수백 개**라 커널 런치 비용이 연산량보다 크다.
   - `_foreach_mul_`, `_foreach_addcmul_`, `_foreach_sqrt` 등으로 같은 공식을 그대로 옮기면 원소별 연산 순서가 같아 bit 동일을 노릴 수 있다. 덤으로 `m_hat`/`v_hat` 임시 텐서 2개(L137-138) 할당도 없앤다.
   - Muon 분기: 같은 shape의 행렬(레이어별 `q_proj` 등)을 쌓아 Newton-Schulz 5회를 `bmm`으로 한 번에 돌리면 런치 수가 레이어 수만큼 줄어든다. [수치 동일] (batched GEMM은 커널이 달라질 수 있음)

6. **패킹 길이 64 배수 올림** [수치 동일] — VRAM 피크 안정화
   - `max_m`이 배치마다 달라져서 CUDA 캐싱 할당기가 매번 다른 크기 블록을 요청하고, 그 결과 **단편화 → 6GB에서 간헐적 OOM 스파이크**가 생길 수 있다. `max_m`을 64 배수로 올리고 늘어난 칸은 `inner_valid=False`로 두면, 손실·SIGReg·ratio는 valid만 보므로 결과가 같다(attention은 마스크된 키가 정확히 0 기여).
   - 참고: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`는 Windows 지원 여부를 확인하지 못했다.

#### C. 증분 추론 캐시 설계 (`generate` 매 바이트 전체 재계산 → 바이트당 O(1) + 청크당 O(#청크))

```text
바이트 t 도착
 └ L1 enc GDN step (레이어별 S + conv 버퍼)  → router p_t (q_t·k_{t-1}, prior용 직전 2바이트/직전 문자 script)
     ├ b_t=0 : dechunk 상태 유지 (a=1)
     └ b_t=1 : 새 청크 → [L2 stage step → …] → center step (GDN S, Lattice r, Attn KV) → dechunk EMA 갱신
 └ L1 dec GDN step → lm_head → 다음 바이트
```

- **GDN-2 한 스텝 점화식** (청크 WY와 수학적으로 같은 형태. 단 erasure 대칭 모드의 `k=√β·k`, `e=k` 처리를 포함해 **구현 후 반드시 동치 테스트**로 확인할 것):
  `S̃ = Diag(α_t)·S_{t-1}`, `u_t = ṽ_t − S̃ᵀe_t`, `S_t = S̃ + k_t u_tᵀ`, `o_t = S_tᵀ q_t`. 감쇠 `α`는 key 차원에 걸린다(`g`가 K축 cumsum). 레이어별 캐시는 `S (H,K,K)`와 q/k/v **pre-conv 값 k−1개**(k=6이면 5개).
- **⚠️ V-blend 지연 확정**: key j의 value는 `blend(v_j, v_{j+1})`라서 **청크 j+1이 와야 확정**된다. 캐시에는 raw `v`를 두고, 새 청크 i가 오면 ① key i−1의 value를 확정하고 ② query i는 `diag=-1` 규칙대로 key ≤ i−1만 본다. sink는 상수라 따로 둔다. Byte-RoPE를 도입하면 키별 `pos`도 캐시에 저장해야 한다.
- **시간 상태가 없는 모듈**: `DepthAttnRes`, `LDMDepthController`는 같은 위치 안에서 깊이 방향으로만 섞으므로 캐시가 필요 없다. Lattice는 레이어별 `r` 벡터와 직전 청크 `byte_pos`(dt용)만 저장하면 된다.
- **⚠️ 경계 판정 뒤집힘**: `b = (p ≥ 0.5)` 하드 판정이라 청크 forward와 스텝 forward의 fp 오차만으로 0.5 근처에서 **경계가 뒤집히고, 이후 청킹 전체가 갈라질** 수 있다. 동치 테스트는 logits 비교 전에 **경계 시퀀스부터 비교**하고, `|p − 0.5| < 1e-4`인 위치는 따로 보고하게 만들 것.
- **구현 순서 (각 단계마다 teacher-forcing 동치 테스트)**: ① `PurePyTorchGDN2.step` 단독 vs 청크 forward `max|Δ|<1e-5` → ② `CausalAttnBlock` KV+V-blend 지연 확정 → ③ 라우터·prior 스텝 → ④ 전체 모델 `step(byte)` vs 전체 forward logits. 각 단계가 독립적으로 검증되니 한 번에 크게 짜는 것보다 안전하다.

#### D. 실속 추가 아이디어

7. **UTF-8 상태별 BPB 분리 측정 (`lead-byte BPB`)** — 학습 변경 0, 평가 지표만 추가 — 8/10
   - continuation byte는 lead byte가 정해지면 거의 결정적이라 loss가 아주 낮다. 그래서 전체 BPB에서는 **모델 차이가 lead byte(=문자 선택) 쪽에 몰려 있는데 평균으로 희석**된다. 8-1의 `state` 텐서로 loss를 `state==0`(새 문자 시작)과 `state∈{1,2,3}`(문자 내부)으로 나눠 기록하면, 50스텝 Pilot처럼 차이가 작은 A/B에서 **신호 대 잡음비가 올라간다**.
   - 언어(ko/en/ja)별로도 쪼개면 "한국어만 좋아지고 영어는 나빠짐" 같은 상쇄를 바로 잡아낼 수 있다. TOP 3와 8-2 ②(Grammar Prior) 판정에 특히 유용하다. 이 둘은 문자 **내부** 바이트 loss를 줄이는 게 목적이라, 전체 평균에는 효과가 잘 안 보일 수 있다.

---

### 8-4. 지피티(Codex) 3라운드 — §8 교차 리뷰 & 신규 아이디어 (2026-11-29)
> 정적 검토 완료 (파일 수정·GPU 실행 없음). **최적화 구현 우선순위**: `DepthAttnRes einsum` → `SIGReg 양수 knot 절반화` → `pack/scatter 벡터화`.

1. **§8 핵심 교정 사항 (구현 시 필수 체크)**:
   - **`GDN-2` 루프 밖 사전계산**: `KW@S`가 매 청크 $K^3$ 연산을 추가해 `K=64/C=32`에서 주요 matmul 연산량이 **~1.7배 증가** → 속도 개선 단정 금지, `solve_triangular` 통합과 분리 실측.
   - **`SIGReg` 절반화**: 원래 17개 정규화 가중치에서 양수 8개만 꺼내 `2*w` 사용 (양수 8개 재정규화 금지!). 절감 대상은 knot 중간 텐서(전체 VRAM의 53% 아님).
   - **`DepthAttnRes einsum`**: history·register가 **동일 softmax 분모** 공유 필수, 4개 gradient 동치 검증.
   - **`pack/scatter` 벡터화**: 선택 순서·빈 행·`inner_pos`·`packed_b` STE gradient 모두 검증 (boolean indexing은 내부 동기화 유발 가능).
   - **`_foreach` / `batched Muon` / `64배수 패킹`**: `_foreach`는 임시 텐서 목록으로 6GB에서 피크 VRAM 증가 주의; batched Muon은 행렬별 NS norm & `row_v.mean()` 유지; 64배수는 65→128 시 attention 연산 증가 실측 필요.
   - **증분 캐시 누락 상태 3종 보완**: ① GDN outer `k_shift`용 직전 정규화(pre-erase) key ② Lattice는 `r_norm(state)`가 아닌 **정규화 전 raw `state` (L616)** ③ Attention `q_conv` 과거 버퍼. `|p-0.5|<1e-4`는 실패 면제 조건 불가.
   - **BPB 분리 지표 용어**: `state==0`은 **"문자 시작 BPB"** (ASCII+멀티바이트 시작 포함), continuation byte도 문자 정체성 payload를 담음. `ln(2)`로 나눠 BPB 환산 + 집단별 바이트 수 병기.

2. **지피티 3라운드 신규 아이디어 2건**:
   - **[7/10] `2L(384→1024) → 3L(384→768→1024)` SVD/QR 부분공간 투영 이식**: 기존 `U(1024×384)`와 `D^T(1024×384)` 열공간을 합친 최대 `768`차원 직교 기저 `P`를 1회 QR/SVD로 추출 → `U_new = P^T U`, `D_new = D P`로 이식해 `384→1024` 선형 연결을 버리지 않고 활용!
   - **[8/10] 증분 캐시 검증용 `고정 경계 재생(Forced-Boundary Replay)` 진단**: 동치 실패 시 전체 forward 경계를 step 경로에 강제 주입해 비교 → "라우터 수치 경계 흔들림" vs "상태·캐시 버그" 즉시 분리.
