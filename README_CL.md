# numpy-grad 的 OpenCL 後端：一步一步的教學

這份文件帶你讀懂 `numpy_grad/cl/`：怎麼把 matmul 和 softmax 搬到顯示卡上跑，
以及為什麼「資料放在哪裡」比「kernel 有多快」更重要。
第二輪（第 10 節）把 transformer 訓練步驟用到的每個 op 都寫成 kernel：
整個步驟留在顯示卡上，每步只上傳 token ids 和 targets、只讀回一個 loss，
nami-lm 大小的模型比 CPU 快 9–17 倍。

NumPy 版本（`numpy_grad/ops.py`）永遠是預設值，也是正確答案的標準。
OpenCL 是選用的：沒有安裝 pyopencl 時，`import numpy_grad` 一樣能用，
所有 CL 測試會自動跳過。

目錄

1. [OpenCL 是什麼（五行說完）](#1-opencl-是什麼五行說完)
2. [先跑起來](#2-先跑起來)
3. [五個名詞：platform、device、context、queue、buffer](#3-五個名詞platformdevicecontextqueuebuffer)
4. [逐行讀 matmul.cl](#4-逐行讀-matmulcl)
5. [softmax.cl：列最大值、exp、加總、reduction](#5-softmaxcl列最大值exp加總reduction)
6. [一個 op 怎麼決定用 NumPy 還是 CL](#6-一個-op-怎麼決定用-numpy-還是-cl)
7. [為什麼每次呼叫都搬資料會很慢](#7-為什麼每次呼叫都搬資料會很慢)
8. [自己加一個新的 op](#8-自己加一個新的-op)
9. [端到端小例子：在 CL 上訓練一個 MLP](#9-端到端小例子在-cl-上訓練一個-mlp)
10. [第二輪：讓整個訓練步驟留在裝置上（每個新 kernel 一小節）](#10-第二輪讓整個訓練步驟留在裝置上)
11. [目前的限制與下一步](#11-目前的限制與下一步)

---

## 1. OpenCL 是什麼（五行說完）

1. OpenCL 是一套開放標準，讓你用一種類似 C 的語言（OpenCL C）寫小函式，叫做 **kernel**。
2. 同一個 kernel 會同時被成千上萬個 **work-item**（工作項，可以想成很輕的執行緒）執行，每個 work-item 處理一小塊資料。
3. kernel 跑在 **device** 上（通常是 GPU），資料必須先從主機記憶體（host，也就是 NumPy 陣列所在的 RAM）複製到顯示卡記憶體。
4. 主機端的 Python（這裡用 pyopencl）負責：編譯 kernel、配置記憶體、把工作排進佇列、在需要時把結果讀回來。
5. AMD、NVIDIA、Intel 的驅動都支援它，所以同一份程式在不同顯示卡上都能跑；本機是 AMD RX 6600 XT。

## 2. 先跑起來

```bash
pip install numpy pyopencl pytest
python -c "import numpy_grad as ng; print(ng.cl.available(), ng.cl.get_device())"
# True <cl.Device gfx1032 | AMD Accelerated Parallel Processing | OpenCL 2.0 AMD-APP (3652.0)>
python -m pytest tests/test_cl.py -q      # CL 的每個 op 都跟 NumPy 對答案
python examples/mlp_cl.py                 # 第 9 節的例子
```

想指定別的裝置，可以設環境變數 `NUMPY_GRAD_CL="平台編號,裝置編號"`，或在程式裡呼叫 `ng.cl.init(platform=0, device=0)`。

最短的用法：

```python
import numpy as np
import numpy_grad as ng
from numpy_grad import Tensor

ng.set_default_dtype(np.float32)            # CL kernel 只做 float32
ng.cl.enable(ops=["matmul", "softmax"])     # 1. 哪些 op 可以用 CL kernel（或 ng.cl.enable("all")）
W = Tensor(np.random.randn(4, 3), requires_grad=True).to("cl")   # 2. 資料放在哪裡
x = Tensor(np.random.randn(8, 4)).to("cl")
p = (x @ W).softmax()                       # 兩個 op 都在顯示卡上，中間沒有任何複製
print(p.device)                             # 'cl'
print(p.to("cpu").data)                     # 明確地複製回主機
print(ng.cl.stats())                        # 每一次主機↔裝置複製都有計數
```

## 3. 五個名詞：platform、device、context、queue、buffer

打開 `numpy_grad/cl/device.py` 的 `Device.__init__`，它照順序做了這幾件事：

| 名詞 | 是什麼 | 程式碼 |
|---|---|---|
| **platform** | 某家廠商的 OpenCL 驅動。一台電腦可能同時有 AMD 和 Intel 兩個 platform。 | `cl.get_platforms()` |
| **device** | 那個驅動看得到的一張 GPU（或 CPU）。 | `p.get_devices()`，預設挑第一張 GPU |
| **context** | 一個「工作空間」：buffer 和編譯好的程式都屬於某個 context。 | `cl.Context([device])` |
| **command queue** | 工作清單。kernel 啟動和資料複製都排進來，依序執行。Python 排完就立刻返回，不等它做完。 | `cl.CommandQueue(ctx)` |
| **buffer** | 顯示卡記憶體裡的一塊位元組。它不知道自己的 shape，只知道大小。 | `cl.Buffer(ctx, flags, nbytes)` |

再加上兩個步驟：

- **program**：把 `kernels/*.cl` 讀進來一起編譯（`cl.Program(ctx, src).build()`），驅動會把編譯結果快取起來。
- **kernel 物件**：`cl.Kernel(program, "matmul")`，再呼叫 `set_scalar_arg_dtypes(...)` 宣告每個純量參數的 C 型別。
  這一行很重要：沒有它，pyopencl 每次啟動 kernel 要花約 **105 µs** 猜型別；有它只要約 **2 µs**
  （量測見 `benchmarks/opencl.md`）。

`ClArray`（同一個檔案）就是「一個 buffer 加上 shape」，只支援 float32、連續排列。
它刻意做得很小：

- `reshape()` 不複製，只換 shape。
- `to_host()` 是**唯一**把資料讀回主機的地方；`upload()` 是**唯一**把資料送上去的地方。兩者都會更新 `ng.cl.stats()`。
- `np.asarray(cl_array)` 會直接丟出 `TypeError`，因為那會是一次「看不見的複製」。要複製就請明確地呼叫 `.to_host()` 或 `Tensor.to("cpu")`。
- `+`、`-`、`+=`、`-=`、乘以純量：全部用同一個 kernel `axpby`（`z = a*x + b*y`，在 `kernels/elementwise.cl`）。
  這些只是為了讓梯度累加和 SGD 更新可以留在裝置上。

另外，在第一次真的把東西放上裝置之前，`pyopencl` 完全不會被 import，所有 op 走的都是原本的 NumPy 路徑。

## 4. 逐行讀 matmul.cl

檔案：`numpy_grad/cl/kernels/matmul.cl`。它計算 `C = op(A) @ op(B)`，`op(A)` 是 (M, K)，`op(B)` 是 (K, N)。

### 先懂兩個詞：work-item 和 work-group

- **work-item**：kernel 的一次執行。這裡**一個 work-item 算 C 的一個元素** `C[r][c]`。
- **work-group**：一組一起被排到同一個運算單元（compute unit）上的 work-item。同一組的成員可以共用一塊很快的 **local memory**，也可以用 `barrier` 互相等待。這裡每組是 16×16 = 256 個 work-item，負責 C 的一個 16×16 方塊（tile）。

主機端怎麼啟動它（`ops_cl.py` 的 `_launch_matmul`）：

```python
gsize = (_round_up(N, TS), _round_up(M, TS), batch)   # 全部 work-item 的數量（3 維）
dev.k["matmul"](dev.queue, gsize, (TS, TS, 1), A.buffer, B.buffer, C.buffer, M, N, K, transA, transB)
#                          ^ global size        ^ local size = 一個 work-group 的大小
```

第 0 維是欄（N），第 1 維是列（M），第 2 維是 batch。M、N 不是 16 的倍數時往上補齊，多出來的 work-item 在 kernel 裡會被擋掉。

### 逐行

```c
#define TS 16
```
tile 的邊長。16×16 = 256，剛好是這張卡一個 work-group 的上限（`max work-group 256`）。

```c
__kernel void matmul(__global const float* A, __global const float* B,
                     __global float* C, int M, int N, int K,
                     int transA, int transB) {
```
`__kernel` 表示這是主機可以啟動的函式。`__global` 表示指標指向顯示卡的主記憶體（大、慢）。
`transA` / `transB` 為 1 時，代表 A 存成 (K, M)、B 存成 (N, K)，也就是「轉置後的樣子」。
反向傳播剛好需要 `dA = G @ Bᵀ` 和 `dB = Aᵀ @ G`；用旗標換個索引方式讀，比先寫出一份轉置的複本便宜。

```c
    int batch = get_global_id(2);
    A += batch * M * K;  B += batch * K * N;  C += batch * M * N;
```
第 2 維的 global id 是「第幾個矩陣」。把三個指標移到這個矩陣的開頭，batched matmul（例如 attention 的 `(B, H, T, d)`）就這樣處理。

```c
    int lr = get_local_id(1);     // 我在 tile 裡的列，0..15
    int lc = get_local_id(0);     // 我在 tile 裡的欄
    int r = get_group_id(1) * TS + lr;   // 我負責 C 的哪一列
    int c = get_group_id(0) * TS + lc;   // 我負責 C 的哪一欄
```
`get_local_id` 是在 work-group 裡的位置；`get_group_id` 是這個 work-group 是第幾組。

```c
    __local float As[TS][TS];
    __local float Bs[TS][TS + 1];
```
`__local` 是 work-group 共用的 local memory：每個 compute unit 只有 64 KiB，但比 `__global` 快很多。
`Bs` 多一欄是常見的小技巧，用來避開 local memory 的 bank conflict（多個 work-item 同時讀同一個記憶體 bank 時要排隊）。

```c
    float acc = 0.0f;
    for (int t = 0; t < K; t += TS) {
```
沿著 K 一次走 16 步。每一步處理 A 的一個 16×16 tile 和 B 的一個 16×16 tile。

```c
        int ka = t + lc, kb = t + lr;
        As[lr][lc] = (r < M && ka < K) ? (transA ? A[ka * M + r] : A[r * K + ka]) : 0.0f;
        Bs[lr][lc] = (kb < K && c < N) ? (transB ? B[c * K + kb] : B[kb * N + c]) : 0.0f;
```
**每個 work-item 只搬一個 A 元素和一個 B 元素**到 local memory。256 個 work-item 合力，就搬好了兩個完整的 tile。
超出矩陣範圍的位置填 0，這樣邊緣不用特別處理（0 乘任何數都不影響總和）。

```c
        barrier(CLK_LOCAL_MEM_FENCE);
```
**等全組都搬完。** 沒有這行，有些 work-item 會在別人還沒寫入時就開始讀 `As`/`Bs`，讀到舊資料。

```c
        for (int k = 0; k < TS; ++k)
            acc += As[lr][k] * Bs[k][lc];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
```
16 次乘加，全部從 local memory 讀。第二個 barrier：等全組都算完，才能進下一輪覆蓋 tile。

```c
    if (r < M && c < N)
        C[r * N + c] = acc;
}
```
補齊用的多餘 work-item 不寫入。

### 為什麼要 tiling？

最直接的寫法是每個 work-item 自己從 global memory 讀 A 的一整列和 B 的一整欄：每次乘加都要讀兩次 global memory。
用 16×16 tile 之後，每個從 global memory 讀進來的值會在 local memory 裡被**重複用 16 次**，global memory 的讀取量變成約 1/16。
GPU 的運算能力遠大於記憶體頻寬，所以 matmul 的速度幾乎由「讀了多少次 global memory」決定。

量測（`benchmarks/opencl.md`，RX 6600 XT）：batch 8 的 FFN up `(512,96)×(96,256)`，CPU 要 178 µs；GPU 在資料已在裝置上、每次啟動後都 `finish()` 時，這個 tiled kernel 約 111 µs（大部分是同步的固定成本），不同步、連續排隊時約 23 µs（這一欄取 benchmark 裡兩個 kernel 中較快的那個）。
benchmark 裡還有一個更快的「register blocking」版本（每個 work-item 算 4×4 個輸出），vocab head 可達約 4 TFLOP/s；為了好讀，這裡先只放 tiled 版本。

## 5. softmax.cl：列最大值、exp、加總、reduction

檔案：`numpy_grad/cl/kernels/softmax.cl`。輸入看成 `(rows, L)`，對最後一維做 softmax。
**一個 work-group（64 個 work-item）負責一列。** 啟動方式：`global = rows * 64`、`local = 64`。

數學上和 `ops.softmax` 完全一樣：`y = exp(x - max) / sum(exp(x - max))`。先減掉最大值，exp 才不會溢位。

### 步驟一：每個 work-item 先處理自己那份

```c
float m = -INFINITY;
for (int i = lid; i < L; i += WG) m = fmax(m, x[i]);
```
work-item `lid` 看第 `lid`、`lid+64`、`lid+128`… 個元素（跨步讀取），得到自己那份的最大值。
這樣不管 L 是 7 還是 4125，同一個 kernel 都能處理。

### 步驟二：tree reduction（樹狀歸約）把 64 個值變成 1 個

```c
float reduce_wg(__local float* red, float v, int is_max) {
    red[lid] = v;                                  // 64 個值放進 local memory
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = WG / 2; s > 0; s >>= 1) {         // s = 32, 16, 8, 4, 2, 1
        if (lid < s)
            red[lid] = is_max ? fmax(red[lid], red[lid + s]) : red[lid] + red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    ...回傳 red[0]
```
第一輪：前 32 個 work-item 各自把 `red[i]` 和 `red[i+32]` 合併；第二輪 16 個……六輪之後答案在 `red[0]`。
64 個值只要 log₂64 = 6 步，而不是 64 步。每一輪之間都要 `barrier`，因為下一輪要讀別人剛寫的值。

### 步驟三：加總，再寫出結果

```c
float sum = 0.0f;
for (int i = lid; i < L; i += WG) sum += exp(x[i] - m);
sum = reduce_wg(red, sum, 0);                      // 同一個 reduction，這次用加法
float inv = 1.0f / sum;
for (int i = lid; i < L; i += WG) y[i] = exp(x[i] - m) * inv;
```

### 反向傳播

`ops.softmax` 的反向是 `dx = s * (g - sum(g * s))`（每一列）。`softmax_bwd` 就是：
先用同一個 reduction 算出每列的 `dot = sum(g * s)`，再讓每個 work-item 寫出 `s * (g - dot)`。
前向算出的 `s` 留在裝置上，被 `_backward` 閉包抓住，反向時直接用，不需要再傳一次。

CPU 上 softmax 特別慢：在 `benchmarks/opencl.md` 裡 48×64×64 要約 1.4 ms，因為 NumPy 要對記憶體掃好幾遍、還要配置暫存陣列；GPU 在資料已在裝置上時只要約 18 µs。

> 順帶一提：這一輪也把 NumPy 的 `ops.softmax` 改成 in-place（`np.exp(s, out=s); s /= ...`），
> 只用一個暫存陣列而不是四個。48×64×64 float32 從約 2.0 ms 降到約 1.4 ms，結果和原本的公式在浮點誤差內相同（`tests/test_ops_v2.py::test_softmax_inplace_matches_textbook`）。

## 6. 一個 op 怎麼決定用 NumPy 還是 CL

`ops.py` 裡每個 op 上面都多了一行裝飾器：

```python
@on_device("matmul")
def matmul(a: Tensor, b: Tensor) -> Tensor:
    ...原本的 NumPy 程式，完全沒改...
```

`numpy_grad/cl/dispatch.py` 的 `on_device` 在每次呼叫時照順序檢查四條規則：

| # | 條件 | 結果 |
|---|---|---|
| 1 | 從來沒有任何東西放上裝置 | 直接跑 NumPy，不做任何檢查（沒有用 CL 時幾乎零成本） |
| 2 | 這次的輸入 Tensor 沒有一個在裝置上 | 跑 NumPy |
| 3 | 這個 op 有被 `ng.cl.enable(ops=[...])` 打開，`ops_cl.py` 有實作，而且接受這個 shape / axis | 跑 CL，**結果留在裝置上** |
| 4 | 其他情況 | 跑 NumPy：先把每個在裝置上的輸入透過 `transfer()` 複製到主機。**每次都計數**，而且每個 op 名稱第一次發生時會發出 warning，說明原因 |

這裡刻意分開兩個問題：

- **資料放在哪裡**由 Tensor 決定：`Tensor.to("cl")`、`Tensor.to("cpu")`、`model.to("cl")`。
- **可以跑哪些 kernel**由 `ng.cl.enable(ops=[...])` 決定。

只打開 kernel 但資料留在主機上，什麼都不會變（規則 2）。這是故意的：下一節會看到，把單一 op 搬上 GPU、但資料每次都來回複製，反而比較慢。

### transfer：一個會反向傳播的「複製」節點

`dispatch.transfer(t, "cpu")` 建立一個普通的計算圖節點：前向把資料複製到主機，`_backward` 把梯度複製回裝置。
所以 autograd 引擎（`tensor.py` 的 `backward()`、拓撲排序）一行都不用改，梯度可以跨裝置流動。
如果原本的 tensor 不需要梯度（例如輸入資料），反向時就不複製。

### CL 版本的 op 長什麼樣子

`ops_cl.py` 的 `matmul` 和 `ops.py` 的結構一模一樣：前向、建立子 Tensor、掛上 `_backward` 閉包。差別只是前向和反向都在啟動 kernel：

```python
A, B = _dev_data(a), _dev_data(b)                    # 已在裝置上就直接用；在主機上就 upload（計數）
C = _launch_matmul(A, B, batch, M, N, K)
out = Tensor(C.reshape(...), _parents=(a, b))

def _bw():
    G = _dev_grad(out.grad)
    if a.requires_grad: _accum(a, _launch_matmul(G, B, batch, M, K, N, transB=True))   # dA = G @ Bᵀ
    if b.requires_grad: _accum(b, _launch_matmul(A, G, batch, K, N, M, transA=True))   # dB = Aᵀ @ G
```

`(B, T, D) @ (D, N)`（Linear 層最常見的情況）會把前面的維度壓成一個大的 M，只啟動一次 kernel；
反向時 `dB = Aᵀ @ G` 自然就把所有 batch 的梯度加在一起。
CL 沒有處理的情況（1 維向量、batch 維度要 broadcast、softmax 的 axis 不是最後一維）會回傳 `NotImplemented`，交給規則 4。

### 看看到底搬了幾次

```python
ng.cl.reset_stats()
...跑一個訓練步驟...
print(ng.cl.stats())
# {'uploads': 4, 'downloads': 4, 'bytes_up': ..., 'bytes_down': ..., 'fallbacks': {'add': 1}}
```
`fallbacks` 告訴你是哪個 op 讓資料離開了裝置。這就是下一個該寫 kernel 的 op。

## 7. 為什麼每次呼叫都搬資料會很慢

數字來自 `benchmarks/opencl.md`（RX 6600 XT 對 i7-4770K + OpenBLAS，float32，nami-lm 的尺寸，單位 µs，中位數）：

| batch | op | CPU | GPU，資料在裝置上、連續排隊 | GPU，每次都 上傳→計算→下載 |
|---|---|---|---|---|
| 8 | qkv 投影 (512,96)×(96,96) | 86 | 17 | 544 |
| 8 | FFN up (512,96)×(96,256) | 178 | 23 | 724 |
| 8 | vocab head (512,96)×(96,4125) | 2849 | 113 | 3650 |
| 8 | softmax (48,64,64) | 1430 | 18 | 790 |
| 32 | FFN up (2048,96)×(96,256) | 559 | 37 | 1302 |
| 32 | vocab head (2048,96)×(96,4125) | 11934 | 395 | 10089 |
| 32 | softmax (192,64,64) | 5827 | 43 | 1725 |

固定成本（同一份量測）：

- 一次空的 kernel 啟動加上 `finish()`（等它做完）：約 **90 µs**。
- 讀回 4 個位元組：也是約 **90 µs**。光是「同步一次」就這麼貴。
- 主機↔裝置頻寬約 2.5–3 GB/s，batch 8 的 vocab head 輸出（8.4 MB）讀回來就要約 3 ms。
- 連續排進佇列、最後才 `finish()` 一次：每多一個 kernel 只多約 2–3 µs。

結論：

1. **每次都複製**（最右欄）幾乎每個 op 都比 CPU 慢，d_model 大小的 matmul 只有 CPU 速度的 0.16–0.74 倍。只有 softmax 和 batch ≥ 32 的 vocab head 例外，因為它們在 CPU 上本來就很貴。
2. **資料留在裝置上**（中間欄），連 batch 8 都快 5–25 倍。
3. 所以 GPU 後端的重點是：整個訓練步驟中資料都留在裝置上，只在最後讀回一個 loss。

### 這一輪的端到端量測

`python benchmarks/cl_train_step.py --batches 8,32 --steps 20`：兩層、nami-lm 大小的 transformer
（d_model 96、6 heads、d_ff 256、seq 64、vocab 4125），float32，AdamW，一個完整訓練步驟（前向＋反向＋更新），20 步的中位數。
CL 這邊用 `model.to("cl")`，只打開 matmul 和 softmax。

| batch | CPU ms/步 | CL ms/步 | CL 時間 / CPU 時間 | 每步上傳次數 | 每步下載次數 | 每步搬運量 | loss 差異 |
|---|---|---|---|---|---|---|---|
| 8 | 99.9 | 135.1 | 1.35（較慢） | 85 | 121 | 44 MB | 4.8e-7 |
| 32 | 375.1 | 359.5 | 0.96（差不多） | 85 | 121 | 132 MB | 4.8e-7 |

量測環境：2026-12-14，`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`。量測期間整機 CPU 負載約 27%，
主要是 Android 模擬器 `Ld9BoxHeadless` 持續佔用約 2 個硬體執行緒；另有兩個 nami-lm 的 `openai_server.py` 在閒置。
**沒有** nami-lm 的 `train.py` 在跑。CPU 的數字因此稍微偏悲觀、也有些雜訊。

這正是設計文件預測的「誠實結果」：只有 matmul 和 softmax 有 kernel 時，**能跑、結果正確（loss 和 CPU 相差 < 1e-6），但不會變快**。原因看搬運次數就知道：

- 每個 Linear 都有 bias，`add` 沒有 kernel，所以每個 matmul 的輸出都要下載回主機做加法，反向時梯度再上傳。
- attention 裡的 `reshape`、`transpose`、乘以縮放係數、`masked_fill` 都在主機上，所以 softmax 的輸入其實在主機上，**CL softmax 在這個模型裡根本沒被用到**（規則 2）。
- `layer_norm`、`gelu`、`embedding`、`cross_entropy` 都會讓資料回到主機。
- AdamW 還沒有 kernel：每個參數每步要下載參數和梯度、再上傳更新後的參數（約 36 次上傳、72 次下載）。

每步搬 44–132 MB，以 2.5–3 GB/s 算就是 15–50 ms 的純複製時間，抵消了 matmul 的加速。
下一步要做的，就是讓 `stats()` 裡的 `fallbacks` 和搬運次數歸零（見第 10 節）。

### 第二輪：所有 op 都有 kernel 之後

`python benchmarks/cl_train_step.py --batches 8,32,128 --steps 20`，同一個模型，但現在每步還多做了
`clip_grad_norm_(…, 1.0)`（nami-lm 的訓練也有），並在每步結束時讀回 loss（`float(loss.data)`）。
CL 這邊 `ng.cl.enable("all")`。每個 CL 量測前先跑 5 步暖身、並清空 memory pool（不這樣做，同一個設定兩次量測可以差到 2 倍）。
連續跑了兩次，兩次都列出來：

| batch | CPU ms/步 | CL ms/步 | 加速 | 每步上傳 | 每步下載 | NumPy fallback | loss 差異 |
|---|---|---|---|---|---|---|---|
| 8 | 102.8 / 103.4 | 11.4 / 11.7 | 9.0x / 8.8x | 2 | 1 | 0 | 1.8e-5 |
| 32 | 363.3 / 361.9 | 21.0 / 21.2 | 17.3x / 17.1x | 2 | 1 | 0 | 1.8e-5 |
| 128 | 1406.9 / 1377.0 | 105.0 / 118.4 | 13.4x / 11.6x | 2 | 1 | 0 | 1.7e-5 |

- 每步 **2 次上傳**：token ids（embedding）和 targets（cross_entropy）。**1 次下載**：4 個位元組的 loss。其他什麼都不搬。
  第一步另外會上傳一次 causal mask（之後從快取拿，見 10.9）。
- loss 和 CPU 相差約 2e-5（loss 約 8，所以相對誤差約 2e-6）：float32 的加總順序不同而已。
- 對照組：同一個新版程式但只打開 `matmul,softmax`（`--ops matmul,softmax`），batch 8 是 102.5 → 94.4 ms，batch 32 是 363.3 → 312.2 ms，
  每步 49 次上傳、49 次下載、33–121 MB。也就是說，加速幾乎全部來自「資料不再來回搬」，而不是 kernel 本身。
- batch 8 時 GPU 大部分時間在等 Python：每步約 260 次 kernel 啟動，每次啟動前 Python 要建 Tensor、算 shape、配置 buffer。
  一個簡單的修正（`ClArray` 裡把 `np.prod` 換成 `math.prod`）就省下約 1–2 ms/步（12.2 → 10.5 ms，單次量測）。
- batch 128 時 GPU 才真的忙起來：每個 kernel 後都 `finish()` 的分項量測（含每次約 90 µs 的同步成本）中，`matmul` 約佔一半（41 ms/步，51 次），
  其次是逐元素、`sum_to`、AdamW 和 clip。所以下一步是換更快的 matmul kernel（第 11 節）。

量測環境：2026-12-14 中午（台北時間），`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`。整機 CPU 負載在量測前後約 27–31%，
主要是 Android 模擬器 `Ld9BoxHeadless`；另有兩個閒置的 nami-lm `openai_server.py`。**沒有** nami-lm 的 `train.py` 在跑。

## 8. 自己加一個新的 op

以一個還沒有的 op：`tanh` 為例，完整走一遍。規則是：**先有 NumPy 版本，再寫 CL 版本**，CL 版本永遠拿 NumPy 版本對答案。

**第 0 步：NumPy 參考版本。** 在 `ops.py` 加上（裝飾器讓它自動參與 NumPy / CL 的選擇）：

```python
@on_device("tanh")
def tanh(a: Tensor) -> Tensor:
    t = np.tanh(a.data)
    out = Tensor(t, _parents=(a,))

    def _bw():
        _accum(a, out.grad * (1.0 - t * t))

    out._backward = _bw
    return out
```

並用 `tests/test_ops.py` 的 `gradcheck(lambda a: ops.tanh(a), (3, 4))` 確認梯度正確。

**第 1 步：寫 kernel。** 在 `numpy_grad/cl/kernels/elementwise.cl` 加上（`kernels/` 裡的所有 `.cl` 會自動一起編譯）：

```c
__kernel void tanh_fwd(__global const float* x, __global float* y, int n) {
    int i = get_global_id(0);
    if (i < n) y[i] = tanh(x[i]);
}
__kernel void tanh_bwd(__global const float* y, __global const float* g,
                       __global float* dx, int n) {
    int i = get_global_id(0);
    if (i < n) dx[i] = g[i] * (1.0f - y[i] * y[i]);   // 用前向的輸出 y 算導數
}
```

`if (i < n)` 不能省：global size 會補齊到 256 的倍數，多出來的 work-item 不能寫入。
（真正的 relu、gelu、silu 等共用一個 `unary` kernel 加上 op 代碼，見 10.4；初學時像這樣一個 op 一個 kernel 比較好讀。）

**第 2 步：登記 kernel 和純量型別。** 在 `device.py` 的 `Device.__init__` 那個字典裡加兩行（`None` 代表 buffer）：

```python
"tanh_fwd": [None, None, i32],
"tanh_bwd": [None, None, None, i32],
```

忘了宣告型別，程式還是會跑，但每次啟動多花約 100 µs。

**第 3 步：寫 CL 版本的 op。** 在 `ops_cl.py` 加上，結構照抄 `ops.tanh`，再登記到檔案最後的 `OPS` 字典：

```python
def tanh(a: Tensor):
    X = _dev_data(a)
    Y = ClArray(a.shape)
    _launch("tanh_fwd", Y.size, X.buffer, Y.buffer, Y.size)   # 一個元素一個 work-item
    out = Tensor(Y, _parents=(a,))

    def _bw():
        if a.requires_grad:
            DX = ClArray(a.shape)
            _launch("tanh_bwd", DX.size, Y.buffer, _dev_grad(out.grad).buffer, DX.buffer, DX.size)
            _accum(a, DX)

    out._backward = _bw
    return out

OPS["tanh"] = tanh
```

**第 4 步：讓 dispatch 知道。** 在 `dispatch.py` 的 `IMPLEMENTED` 加上 `"tanh"`
（`tests/test_cl_ops.py::test_implemented_list_matches_ops_cl` 會檢查它和 `OPS` 一致）。

**第 5 步：寫測試，跟 NumPy 對答案。** 在 `tests/test_cl_ops.py`：

```python
@pytest.mark.parametrize("shape", [(1,), (7, 5), (8, 64, 256)])
def test_tanh_matches_numpy(cl_all, shape):
    check(lambda a: ops.tanh(a), shape)
```

`check` 會用 float64 的 NumPy 版本當標準答案，比較前向輸出和每個輸入的梯度；`cl_all` 這個 fixture 打開所有 CL op，並在測試結束時檢查沒有任何 op 退回 NumPy。

**第 6 步：確認搬運次數真的變少。** 在模型裡用到它，跑 `benchmarks/cl_train_step.py`，看 `stats()` 的 `fallbacks` 是否還是 0。

## 9. 端到端小例子：在 CL 上訓練一個 MLP

檔案：`examples/mlp_cl.py`。三條螺旋臂、二維座標、三個類別，一個 `2 → 64 → 3` 的 MLP，用 SGD 訓練 300 步。
第二輪之後它整個在裝置上跑。

```python
ng.set_default_dtype(np.float32)
model = Sequential(Linear(2, 64), ReLU(), Linear(64, 3))

ng.cl.enable("all")                          # 1. 哪些 kernel 可以跑：全部
model.to("cl")                               # 2. 權重放在裝置上（原地搬移，optimizer 不受影響）
x = Tensor(x_np).to("cl")                    # 3. 資料也放上去（只做一次）
onehot = Tensor(np.eye(3)[y_np]).to("cl")

opt = SGD(model.parameters(), lr=1.0)
for step in range(301):
    opt.zero_grad()
    probs = model(x).softmax()               # matmul、+ bias、relu、softmax：全部是 CL kernel
    nll = -((probs * onehot).sum(axis=-1) + 1e-9).log().mean()   # loss 也在裝置上算
    nll.backward()                           # 反向的每個 kernel 也在裝置上
    opt.step()                               # SGD 的 p.data -= lr * p.grad 也在裝置上（axpby kernel）
    if step % 50 == 0:
        print(float(nll.data), ...)          # 只有印出來的時候才讀回主機
```

執行結果：

```
device: <cl.Device gfx1032 | AMD Accelerated Parallel Processing | OpenCL 2.0 AMD-APP (3652.0)>
step   0  loss 1.3068  acc 0.46
step  50  loss 0.3133  acc 0.94
step 100  loss 0.1758  acc 0.97
...
step 300  loss 0.0661  acc 1.00
copies over the last 300 steps: {'uploads': 0, 'downloads': 12, 'bytes_up': 0, 'bytes_down': 21624, 'fallbacks': {}}
```

把 `DEVICE = "cl"` 改成 `"cpu"`，印出來的 loss 和準確率完全一樣。

讀這個輸出：300 步裡 **0 次上傳**；12 次下載全部來自 `print`（每 50 步讀一次 loss 和 `probs`，共 6 次）。
第一輪只打開 matmul 和 softmax 時，同樣 300 步是 1200 次上傳、1206 次下載，每一次都是 `add`（bias）退回 NumPy 造成的。

## 10. 第二輪：讓整個訓練步驟留在裝置上

目標：nami-lm 大小的 transformer 訓練步驟（embedding → 2 個 block → layer norm → vocab head → cross-entropy → backward → clip → AdamW）
**每步只上傳 token ids 和 targets、只讀回 loss**。做法很單純：把 `stats()` 的 `fallbacks` 裡出現的 op 一個一個寫成 kernel，直到它變成空的。

| 檔案 | kernel | 用在哪些 op |
|---|---|---|
| `elementwise.cl` | `binary`、`unary`、`unary_bwd`、`masked_fill`、`axpby`、`fill` | add/sub/mul/div（含 broadcasting）、neg、pow、exp、log、sqrt、relu、gelu、silu、transpose、masked_fill |
| `reduce.cl` | `sum_to` | sum、mean、以及所有 broadcasting 的反向 |
| `layernorm.cl` | `layernorm_fwd`、`layernorm_bwd` | layer_norm（融合） |
| `embedding.cl` | `embedding_fwd`、`embedding_bwd` | embedding |
| `loss.cl` | `cross_entropy_fwd`、`cross_entropy_bwd` | cross_entropy（融合 softmax + NLL） |
| `optim.cl` | `adamw`、`sumsq`、`clip_coef`、`scale_by` | `nn.AdamW`、`nn.clip_grad_norm_` |

`ng.cl.enable("all")` 打開全部；也可以只開一部分，例如 `ng.cl.enable(ops=["matmul", "layer_norm"])`，其餘的照第 6 節的規則 4 退回 NumPy（有計數、有警告）。
每個 op 的正確性都在 `tests/test_cl_ops.py` 用 NumPy 版本對答案（前向和梯度）。

### 10.1 記憶體池（memory pool）

一個訓練步驟會產生上千個暫時的陣列。每次都向驅動要新的顯示卡記憶體（`cl.Buffer(...)`）很慢，
所以 `device.py` 改用 pyopencl 的 `MemoryPool`：陣列被回收時，buffer 不還給驅動，而是留在池子裡給下一個同樣大小的陣列用。

為什麼這樣是安全的？我們只有**一個依序執行（in-order）的 queue**。一個 buffer 被回收、再被新陣列拿去寫的時候，
那個「寫」的 kernel 一定排在所有「讀舊資料」的 kernel 後面，所以不會讀到被覆蓋的資料。

### 10.2 broadcasting：用 stride 0 讀同一個元素

`(B, T, N) + (N,)`（Linear 的 bias）這種加法，NumPy 會自動 broadcast。kernel 裡的做法是：

1. 把每個 shape 在左邊補 1，補到 4 維：`(N,)` → `(1, 1, 1, N)`。
2. 每個輸入給 4 個 **stride**（往下一格要跳幾個元素）。被 broadcast 的維度，stride 設成 **0**：不管走到第幾格，都讀同一個元素。
   bias 的 stride 是 `(0, 0, 0, 1)`。
3. 每個 work-item 負責一個輸出元素：把自己的編號 `i` 拆成 4 個座標，再用 stride 算出要讀 a 和 b 的哪個位置。

```c
int offset4(int i, int d1, int d2, int d3, int s0, int s1, int s2, int s3) {
    int i3 = i % d3;  i /= d3;
    int i2 = i % d2;  i /= d2;
    int i1 = i % d1;
    int i0 = i / d1;
    return i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3;
}
```

`binary` kernel 用一個 `op` 參數選加減乘除，所以 4 種運算共用一個 kernel。

**反向**：前向時 bias 被「複製」到每一列，所以反向時它的梯度要把每一列**加起來**。
這就是 NumPy 版本的 `_unbroadcast`，在 CL 上由 `ops_cl._accum` 呼叫 `sum_to`（10.6）完成：
梯度的 shape 和參數不同時，就把多出來的維度加總掉。

### 10.3 常數純量：當成 kernel 參數，不用上傳

attention 裡有 `scores * (1.0 / np.sqrt(hd))`。`Tensor.__mul__` 會把 `0.25` 包成一個在主機上的 0 維 Tensor。
如果照一般規則把它上傳，每步會多出好幾次小小的上傳（每次都要同步）。

`ops_cl._host_scalar` 會認出「在主機上、只有 1 個元素、不需要梯度」的 Tensor，把它的值當成 kernel 的 `float p` 參數直接傳進去：
`x * c`、`x + c`、`c - x`、`c / x` 都變成一次 `unary` kernel。測試 `test_scalar_ops` 檢查這些運算沒有任何額外上傳。

### 10.4 unary 與它的導數：gelu、silu、pow…

`unary(op, z, x, n, p)` 用一個 `switch` 包含所有單一輸入的函式；`unary_bwd(op, dx, x, g, n, p)` 算 `g * f'(x)`。
公式和 `ops.py` 一字不差，例如 gelu：

```c
case U_GELU: r = 0.5f * v * (1.0f + tanh(GELU_C * (v + 0.044715f * v * v * v))); break;
```

兩個值得一看的細節：

- `pow(x, p)` 在 OpenCL 裡 x 為負數時是 NaN（NumPy 的 `(-2.0) ** 3` 卻是 -8）。`pow_any` 在 p 是整數時改用 `pown`。
- exp 和 sqrt 的導數用**前向的輸出**最簡單（`d exp = e`、`d sqrt = 0.5 / s`），所以它們的反向拿輸出 `Z` 而不是輸入 `X`。

### 10.5 reshape 免費，transpose 是一次複製

- `reshape` 不需要 kernel：`ClArray.reshape` 只是同一個 buffer 換一個 shape（記憶體排列沒變）。反向也一樣，只是 reshape 回去。
- `transpose` 會改變記憶體排列，所以需要真的搬資料。它重用 10.2 的 `binary` kernel（`OP_COPY`）：
  輸出照順序寫，輸入用「**換過順序的 stride**」讀。例如 `split_heads` 的 `(B, T, H, d) → (B, H, T, d)`，
  stride 從 `(T·H·d, H·d, d, 1)` 換成 `(T·H·d, d, H·d, 1)`。反向就是用反向的排列（`np.argsort(axes)`）再搬一次。

### 10.6 sum_to：一個 work-group 算一個輸出

`sum_to(out, x, X0..X3, O0..O3)` 把 x 加總成 out，out 的每一維不是和 x 一樣（保留），就是 1（加總掉）。
`sum(axis=...)`、`mean`（加總後乘 1/n）、bias 的梯度，全部用它。

每個**輸出元素**分配一個 64 人的 work-group：64 個 work-item 跨步分攤要加的元素，最後用和 softmax 一樣的 tree reduction（第 5 節）合成一個數。
bias 的梯度 `(B·T, 96) → (96,)` 就是 96 個 work-group，每組加 B·T 個數。

### 10.7 layer_norm：融合成一個 kernel

一列一個 work-group：兩次 reduction 算出平均和變異數，再寫出 `(x - mean) * rstd * gamma + beta`。
它只把每列的 `mean` 和 `rstd`（2 個 float）存起來給反向用，而不是存整個 `xhat` 陣列：反向時重新算 `xhat` 比從記憶體讀還便宜。

反向公式和 `ops.layer_norm` 一樣：`dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))`，同樣一列一個 work-group、兩次 reduction。
kernel 同時寫出 `g * xhat`，`gamma` 的梯度就是把它沿著列加總，交給 `_accum` → `sum_to`。

### 10.8 embedding：gather 和用 atomic 做的 scatter-add

前向很簡單：每個 work-item 讀 `table[idx[n] * D + d]`。token ids 是每步唯一必須上傳的東西之一（`device.upload_int`，存成 int32）。

反向是 **scatter-add**：`dtable[idx[n]] += g[n]`。同一個 token 在 batch 裡常出現很多次，
所以會有好幾個 work-item **同時**加到同一個位置。普通的 `+=` 是「讀、加、寫」三步，兩個 work-item 交錯執行時其中一個的結果會被蓋掉。

OpenCL 1.2 沒有浮點數的 atomic 加法，所以用 `atomic_cmpxchg`（比較後交換）自己做一個：

```c
void atomic_add_float(volatile __global float* p, float v) {
    union { unsigned int u; float f; } old, sum;
    do {
        old.f = *p;                 // 1. 讀目前的值
        sum.f = old.f + v;          // 2. 算新的值
    } while (atomic_cmpxchg((volatile __global unsigned int*)p, old.u, sum.u) != old.u);
}                                   // 3. 只有在記憶體裡還是 old 時才寫入；被別人搶先就重來
```

`union` 讓同一個 32 位元同時被看成 float 和 unsigned int，因為 `atomic_cmpxchg` 只接受整數。
測試 `test_embedding_with_repeated_ids` 故意讓 ids 只有 7 種、重複很多次，確認一次加法都沒有遺失。
（加法的順序每次可能不同，所以結果在 float32 的最後一位可能有差，但都在誤差內。）

### 10.9 masked_fill 和常數快取

causal mask 是 `(T, T)` 的布林陣列，要套到 `(B, H, T, T)` 的 scores 上：mask 用 10.2 的 broadcasting stride 讀，所以一份 mask 給所有 batch 和 head 用。

問題是 `MultiHeadAttention.forward` 每次都用 `np.triu(...)` **重新建立**這個 mask。為了不要每步上傳，
`device.constant(mask)` 用「shape + 內容的位元組」當 key 做快取：內容一樣就直接拿裝置上那一份。
所以 mask 只在第一步上傳一次（有計數），之後都是 0 次。這個快取只適合小的、真的不變的陣列。

反向：被填掉的位置梯度是 0，所以反向就是對梯度再做一次 `masked_fill(g, mask, 0)`。

### 10.10 cross_entropy：融合 softmax 和 NLL

vocab head 輸出 `(B·T, 4125)` 的 logits。分開寫成 softmax → log → 取 target → mean 會產生好幾個這麼大的暫存陣列。
融合版本一列一個 work-group：

- 前向：`lse = max + log(sum(exp(x - max)))`（和 softmax 一樣先減最大值），每列 loss = `lse - x[target]`，只存每列的 `lse`。
  最後用 `sum_to` 加總、乘 1/N 得到平均 loss，它是裝置上的一個 0 維 `ClArray`。
- 反向：`dx = (softmax(x) - onehot(target)) * g / N`，softmax 由存起來的 `lse` 重新算：`exp(x - lse)`。
  `g`（loss 的梯度）也在裝置上，kernel 直接讀 `G[0]`，不需要讀回主機。

`float(loss.data)` 是每步**唯一**的下載：4 個位元組。

### 10.11 AdamW 和梯度裁剪：不在中途同步

- `nn.AdamW` 對 CL 參數把 `m`、`v` 放在裝置上，每個參數一次 `adamw` kernel 做完整個更新（weight decay、兩個動量、bias correction）。
  `1 - beta^t` 在主機上算好，當成 kernel 參數傳進去。
- `nn.clip_grad_norm_` 要先知道**所有**梯度的總長度，才能決定縮放比例。最直接的寫法是把長度讀回主機，但那是每步一次同步（約 90 µs，加上等待前面所有 kernel 做完）。
  裝置上的做法分三步：
  1. `sumsq`：每個梯度一個 work-group，把平方和寫到 `NORMS[k]`；
  2. `clip_coef`：一個 work-item 把 `NORMS` 加起來、開根號，把縮放比例寫到 `SCALE[0]`；
  3. `scale_by`：每個梯度乘上 `SCALE[0]`，這個數是 kernel **在裝置上讀的**。

  於是 `clip_grad_norm_` 回傳的總長度也是裝置上的純量；只有在你 `float(...)` 它時才會下載（有計數）。

## 11. 目前的限制與下一步

目前：

- 只有 float32、C 連續陣列，最多 4 維。`Tensor.to("cl")` 會把 float64 轉成 float32。
- 還會退回 NumPy 的情況（都有計數和警告）：`dropout`（需要裝置上的亂數，還沒寫；nami-lm 大小的這個模型沒用到）、
  `softmax` 的 axis 不是最後一維、1 維向量或 batch 維度要 broadcast 的 `matmul`、超過 4 維的陣列、
  以及「會讓 shape 變大」的常數（例如 `(1, 1)` 的常數乘 `(N,)` 的 tensor）。
- `clip_grad_norm_` 要求梯度全部在同一邊（全部 CPU 或全部 CL）。
- embedding 的 scatter-add 用 atomic，加法順序不固定，結果在 float32 最後一位可能每次不同。

下一步：

1. matmul 是 batch 128 時最大的成本（約一半）。換成 register blocking 版本（`benchmarks/opencl_bench.py` 裡的 `mm_reg`，vocab head 約快 2 倍），
   `dW = Xᵀ·dY` 這種 K 很大的形狀再加上 split-K。
2. batch 8 時瓶頸是 Python：每步約 260 次 kernel 啟動，每次都要建 Tensor 和 ClArray。可以融合更多 op（例如 bias + gelu、AdamW 一次處理所有參數）來減少啟動次數。
3. 用裝置上的亂數（例如以 `(seed, i)` 做 hash）寫 `dropout`，讓有 dropout 的模型也能整個留在裝置上。
4. 接到 nami-lm 的 `train.py`：`model.to("cl")`、`ng.cl.enable("all")`，並把 batch 提高到 32 以上（學習率和 warmup 需要重新調）。

讀程式的建議順序：`cl/kernels/matmul.cl` 對照 `ops.matmul` → `cl/ops_cl.py` 的 `matmul` → `cl/dispatch.py` → `cl/device.py`，
然後是 `elementwise.cl` 的 `binary`（broadcasting）→ `reduce.cl` → `layernorm.cl` → `embedding.cl` → `loss.cl` → `optim.cl`。
