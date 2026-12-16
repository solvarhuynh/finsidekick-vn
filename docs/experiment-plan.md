# Kế hoạch thực nghiệm

Tài liệu đi kèm [`project-spec.md`](project-spec.md). Tài liệu này chốt giao thức *trước khi* có
bất kỳ model nào, để kết quả không thể bị diễn giải theo kiểu "thấy kết quả rồi mới đặt luật".

## 0. Chính sách split và đánh giá (đóng băng)

| tập con | nguồn | số lượng | lỗi | dùng để |
|---|---|---|---|---|
| fit (`train.txt`) | official train trừ validation | 1.981 | 209 | cập nhật gradient |
| validation (`val.txt`) | official train, mẫu stratified, seed 42 | 350 | 37 | chọn model, chọn ngưỡng, ablation |
| test (`test.txt`) | official test, giữ nguyên | 1.004 | 110 | chỉ báo cáo cuối cùng |

Quy tắc:

1. Official test split không bao giờ được dùng để train, early stopping, chọn ngưỡng hay chọn
   kiến trúc. Mỗi họ model chỉ được đánh giá cuối cùng một lần.
2. Mọi ngưỡng quyết định được chọn trên validation và đóng băng trước khi chạm test.
3. Validation split được tạo bằng stratification theo nhãn. Kiểm tra ảnh gần trùng
   (32×32 grayscale, cosine ≥ 0,95) **không** tìm thấy nhóm trùng nào, nên grouping hiện là no-op;
   code vẫn được giữ trong `src/indvis/splits.py` để luận điểm này được kiểm tra lại chứ không
   phải giả định.
4. Mọi run ghi lại: đường dẫn + hash config, git commit, seed, hash split manifest, thiết bị,
   thời gian chạy.
5. Số liệu báo cáo do script sinh ra và lưu dưới `reports/experiments/`, không bao giờ gõ tay.

Validation nhỏ (350 ảnh, 37 mẫu dương): một split val đơn lẻ có thể dao động vài điểm F1. Giảm
nhẹ: 3 seed mỗi cấu hình, báo cáo trung bình ± độ lệch chuẩn, coi khác biệt nhỏ hơn độ tán của
seed là nhiễu. Nếu phương sai quá khó kiểm soát, chuyển sang 5-fold cross-validation *trên
training pool* (các fold val xoay vòng, test vẫn đóng băng) — quyết định trước, không quyết định
sau khi đã thấy kết quả.

## 1. Task A — phân loại lỗi nhị phân (PASS/FAIL)

Đầu vào: toàn ảnh được resize về kích thước cố định nhưng giữ tỉ lệ khung (ảnh là panel
~230×640; resize thành hình vuông sẽ làm biến dạng hình học vốn định nghĩa một vết xước). Kích
thước resize chính xác là một hyperparameter nhưng phải giống nhau giữa lúc train và lúc đánh giá
của cùng một model.

### Ma trận thí nghiệm

| id | model | mục đích | biến chính |
|---|---|---|---|
| A0 | dự đoán hằng (luôn PASS) | sàn: cho thấy vì sao accuracy vô nghĩa | — |
| A1 | CNN nhỏ từ đầu (4 khối conv) | có thực sự cần transfer learning? | — |
| A2 | ResNet-18, trọng số ImageNet | baseline chính | resize 224×640 vs 224×224 |
| A3 | A2 + augmentation | augmentation có giúp khi chỉ có 209 mẫu dương? | hflip, xoay nhẹ, brightness/contrast, random crop |
| A4 | A2 + trọng số loss | xử lý mất cân bằng | BCE vs BCE(pos_weight) vs focal |
| A5 | A2/A3 + nghiên cứu ngưỡng | điểm vận hành | quét ngưỡng trên val, F1 và recall@FPR |
| A6 | ensemble / TTA (tùy chọn) | khoảng cách còn lại có phải do phương sai model? | 3 seed, hflip TTA |

### Quyết định cố định

* Loss: binary cross-entropy với logits (các lựa chọn khác chỉ được thử ở A4).
* Optimizer: AdamW, cosine schedule; learning rate được chọn trên validation cho từng họ model.
* Early stopping trên validation PR-AUC, patience ghi trong config.
* Metric báo cáo: PR-AUC, ROC-AUC, F1 tại ngưỡng chọn trên val, recall tại FPR ≤ 1% / 5%,
  confusion matrix, bootstrap 95% CI trên test set.
* Augmentation không được phá tính vật lý: xoay mạnh và lật dọc làm thay đổi hình dạng của
  "một vết xước". Mọi augmentation đều được biện luận trong ghi chú run, không thêm mặc định.

## 2. Task B — phân vùng lỗi (định vị)

Đầu vào: ảnh nguyên độ phân giải (hoặc giảm độ phân giải 0,5× có ghi chép rõ, khi đó được đánh
giá như một ablation về độ phân giải phân vùng chứ không phải chi tiết phụ). Đầu ra: một logit
mỗi pixel.

### Ma trận thí nghiệm

| id | model | mục đích | biến chính |
|---|---|---|---|
| B0 | dự đoán mask trung bình | sàn: "luôn đoán một vết cố định" đạt bao nhiêu? | — |
| B1 | U-Net nhỏ, từ đầu | kiến trúc một mình có đủ không? | — |
| B2 | U-Net + encoder ResNet-18 pretrained | baseline chính | độ sâu encoder |
| B3 | B2 + loss/mất cân bằng | lỗi rất nhỏ so với nền | BCE+Dice vs chỉ Dice vs BCE có pos_weight |
| B4 | B2 + độ phân giải | giảm độ phân giải có phá lỗi mỏng không? | 1,0× vs 0,5× |
| B5 | B2 + nghiên cứu ngưỡng | điểm vận hành pixel | quét trên val, chọn theo Dice rồi kiểm tra ở précision cao |

### Quyết định cố định

* Lỗi rất nhỏ: diện tích lỗi median ~1,5% panel, nhỏ nhất quan sát được 23 px. Pixel accuracy bị
  cấm làm metric chính.
* Mask được nhị phân hoá tại > 127 để train/đánh giá; ngưỡng dự đoán là một hyperparameter được báo cáo.
* Metric mức vùng được tính bằng connected components trên mask dự đoán tại ngưỡng đã chọn, ghép
  với các thành phần ground truth tại IoU ≥ 0,1 / 0,3.
* Được đánh giá trên hình học mask gốc khi model xuất ở độ phân giải đầy đủ; mọi phép upsampling
  dùng để chấm điểm đều được nêu rõ.

## 3. Giao thức phân tích chung

1. **Chọn ngưỡng.** Với mỗi model, quét ngưỡng trên validation và chọn theo tiêu chí chính nêu
   trong đặc tả (F1 cho T1; Dice cho T2). Đóng băng. Sau đó mới đánh giá test.
2. **Bất định.** Bootstrap 1.000 lần trên test set cho mọi metric đầu bảng; báo cáo khoảng phân
   vị 2,5–97,5.
3. **Phân tích lỗi.** Xem các false-negative và false-positive tại ngưỡng đã chọn; chia nhóm theo
   diện tích lỗi (nhỏ/trung bình/lớn) và theo độ tương phản của lỗi. Viết ra kiểu lỗi chiếm ưu thế
   trước khi cố gắng sửa nó.
4. **Kỷ luật so sánh.** So sánh các model trên cùng split, cùng resize, cùng chính sách ngưỡng.
   Model thắng nhờ đổi tiền xử lý được báo cáo là ablation tiền xử lý, không phải thắng kiến trúc.
5. **Kết quả âm tính là kết quả.** Nếu một cấu hình kém hơn và hiểu được lý do, nó được ghi vào
   ghi chú run kèm bằng chứng.

## 4. Checklist tái lập (mỗi run)

- [ ] file config đã commit dưới `configs/`, kèm hash trong bản ghi kết quả
- [ ] git commit hash được ghi lại
- [ ] hash split manifest được ghi lại (`data/splits/splits.json`)
- [ ] seed cố định (Python, NumPy, PyTorch; ghi chú về tính tất định của CUDA)
- [ ] resize / chuẩn hoá / augmentation được ghi lại
- [ ] thiết bị và thời gian chạy được ghi lại
- [ ] metrics JSON do script đánh giá ghi ra, không gõ tay
- [ ] figure được sinh lại từ prediction đã lưu, không phải từ trạng thái notebook

## 5. Ngân sách thời gian (~40 giờ)

| milestone | công việc | giờ |
|---|---|---|
| M1 | thiết lập, đặc tả, kế hoạch, audit, splits, tests | 6 |
| M2 | phân loại: A0–A5, nghiên cứu ngưỡng, viết báo cáo | 9 |
| M3 | phân vùng: B0–B5, gallery overlay, viết báo cáo | 11 |
| M4 | tối ưu: export, độ trễ, đánh đổi accuracy/độ trễ | 6 |
| M5 | dịch vụ suy luận + smoke test | 5 |
| M6 | báo cáo cuối, kết quả âm tính, hồi tưởng | 3 |

Phần đệm cố ý rất mỏng: nếu một milestone vượt thời gian, cắt phạm vi (bớt ablation), không cắt
chuẩn báo cáo.

## 6. Mẫu báo cáo (mỗi thí nghiệm)

```
## <id> <tên>
Config: configs/<file>.yaml (tiền tố sha256)   Commit: <hash>   Seed(s): <n>
Split: data/splits (val seed 42)                Thiết bị: <gpu>  Thời gian chạy: <hh:mm>
Tiền xử lý: <resize, chuẩn hoá, augmentation>

Validation: <bảng metric tại ngưỡng đã chọn>
Test (đánh giá một lần): <bảng metric + bootstrap CI>
Phân tích lỗi: <kiểu lỗi chiếm ưu thế, ví dụ>
Quyết định: <chấp nhận / loại / xem lại, và vì sao>
```

## 7. Rõ ràng những gì không làm ở M2/M3

* Không test-time training, không pseudo-labelling trên test.
* Không tìm kiếm kiến trúc ngoài ma trận đã liệt kê (ngân sách thời gian là 40 giờ).
* Không tuyên bố sẵn sàng triển khai trước M5, và không có con số độ trễ trước khi đo thực tế.

## 8. Quyết định triển khai M2 (2026-12-16)

Phần này ghi lại các lựa chọn cụ thể đã hiện thực trong code M2 và lý do, để khi đọc kết quả
có thể truy ngược về quyết định. Mọi thông số đều có trong file `configs/cls_*.yaml`; con số
dưới đây chỉ để giải thích, không phải nguồn sự thật.

### 8.1 Tiền xử lý

- **Canvas `[448, 160]` (cao × rộng)**, giữ nguyên tỉ lệ ảnh (`ImageOps.pad`, nội suy BICUBIC).
  Ảnh gốc có median 229 × 637 (rộng × cao) nên khi đưa vào canvas 160 × 448 thì ảnh được thu
  nhỏ ~0.70 lần theo cạnh dài và không bị biến dạng. Vùng lỗi median 2.221 px vẫn còn ~1.100 px
  — đủ chi tiết cho một bộ phân loại toàn ảnh.
  - Từ chối 224 × 224: ép một ảnh 229 × 637 thành vuông làm méo hình học ~2.8 lần và mất
    ~65% chi tiết theo cạnh dài; lỗi nhỏ (min 23 px) sẽ bị nhoè.
  - Chi phí tính toán của 448 × 160 (71.680 px) lớn hơn 224² (50.176 px) ~1.4 lần — chấp nhận được.
- **Padding bằng màu median của chính ảnh** (tính trên bản thu nhỏ 32 × 32), không phải màu đen:
  viền đen tạo ra một cạnh tương phản nhân tạo mà lúc suy luận thật có thể không có.
- **Chuẩn hoá ImageNet** (mean/std) cho cả hai họ mô hình, kể cả `small_cnn` từ đầu, để mọi
  thí nghiệm dùng chung một tiền xử lý — chỉ kiến trúc/trọng số là biến số.
- **Augmentation chỉ dùng cho A3** (huấn luyện): lật ngang (`hflip`), xoay ±3° (tô viền bằng màu
  median), `ColorJitter` 0.2. Không lật dọc: lỗi trên bề mặt không có tính đối xứng trên–dưới rõ
  ràng và lật dọc có thể tạo mẫu không thực tế. Không random crop: cắt ngẫu nhiên có thể cắt
  mất đúng vùng lỗi nhỏ và biến ảnh DEFECT thành trông như PASS (nhãn sai).
- **Không load split test** ở bất kỳ đâu trong pipeline huấn luyện. `ClassificationDataset` từ
  chối `subset="test"`; `build_dataloaders` từ chối nếu id trong `train.txt`/`val.txt` có trường
  `split != "train"` trong manifest — hai lớp bảo vệ độc lập, có test riêng.

### 8.2 Mô hình

| tên | mô tả | tham số học |
|---|---|---|
| `majority` | A0, không phải mạng nơ-ron: score hằng 0 → tất cả PASS | 0 |
| `small_cnn` | 4 block conv (32/64/128/256, mỗi block 2× conv3×3 + BN + ReLU + maxpool), GAP, dropout 0.1, Linear(256, 1) | ~1.17 M |
| `resnet18` | torchvision ResNet-18, trọng số ImageNet (hoặc random nếu `pretrained: false`), `fc` thay bằng Linear(512, 1) | ~11.18 M |

Cả hai trả về logit shape `(B,)` (không phải xác suất; sigmoid chỉ áp dụng khi tính metric).

### 8.3 Loss và tối ưu

- **`BCEWithLogitsLoss`** — gộp sigmoid + binary cross-entropy, ổn định số học hơn
  `sigmoid` rồi `BCELoss`. Target là 0/1.
- **`pos_weight`**: `none` (mặc định A1, A2, A3), `auto` cho A1w/A4 = `(n_train − n_pos)/n_pos`
  = (1.981 − 209)/209 ≈ 8.48, tính **chỉ từ split train**. Nó nhân số hạng lỗi của mẫu lỗi, để
  model không đạt "accuracy tốt" bằng cách đoán PASS hết. `auto` làm tăng recall nhưng có thể
  giảm precision; vì vậy nó là một biến thể riêng (A1w, A4) chứ không phải mặc định.
- **Optimizer**: AdamW (A1: lr 1e-3; A2–A4: lr 3e-4; weight_decay 1e-4), **CosineAnnealingLR**
  trên tổng số epoch. `grad_clip = 1.0` (cắt tổng norm gradient).
- **AMP**: bật khi chạy CUDA (`autocast` + `GradScaler`); tự tắt trên CPU.
- **Checkpoint / early stopping**: theo `val_average_precision` (AP trên validation), patience 5.
  Không early-stop theo val loss vì loss bị chi phối bởi lớp đa số; AP mới phản ánh xếp hạng
  mẫu lỗi so với mẫu bình thường. Checkpoint tốt nhất được nạp lại để tính metric cuối.

### 8.4 Metrics và ngưỡng

- **Average Precision (AP)** ở đây là *step-interpolated* (tương đương
  `sklearn.metrics.average_precision_score`, tổng `(R_n − R_{n−1}) · P_n` trên ngưỡng phân biệt
  được), **không phải** COCO 101-point interpolation, **không phải** diện tích hình thang dưới
  đường precision–recall (trapezoidal PR-AUC cho số khác, thường cao hơn khi PR không đơn điệu).
  Có test đối chiếu với scikit-learn (kể cả khi score bị trùng).
- **ROC-AUC** định nghĩa Mann–Whitney (xác suất score lỗi > score bình thường + 0.5 khi bằng).
- **Tại ngưỡng**: precision, recall, F1, specificity, balanced accuracy, confusion `tp/fp/tn/fn`,
  **false accept rate** = `fn/(tp+fn)` (mẫu lỗi bị nhận nhầm là PASS — tốn kém nhất trong sản
  xuất), **false reject rate** = `fp/(tn+fp)` (mẫu tốt bị loại).
- **Chọn ngưỡng chỉ trên validation**, báo cáo 3 chính sách:
  - `max_f1` (mặc định): ngưỡng tối đa F1.
  - `recall_floor`: specificity cao nhất sao cho recall ≥ `recall_target`. `0.95` là **giả định
    minh hoạ về nhu cầu vận hành**, không phải yêu cầu đã được xác nhận — cần người dùng chốt.
  - `fixed` (dùng cho A0, ngưỡng 0.5) — vì score hằng nên không chọn ngưỡng được.
- **Khoảng tin cậy 95%**: percentile bootstrap (1.000 lần, seed 42) trên validation để nhắc rằng
  chỉ có 37 mẫu lỗi trong val → CI sẽ rộng, đặc biệt cho recall.

### 8.5 Thay đổi so với ma trận ban đầu

- Thêm **A1w** (`cls_a1w_smallcnn_weighted.yaml`): đối chứng có trọng số của A1, để tách hiệu
  ứng kiến trúc khỏi hiệu ứng cân bằng lớp.
- `A3` đưa vào kế hoạch ở M2 dưới dạng "ResNet-18 + augmentation"; chưa có kết quả.
- Không đổi ID nào khác (A0, A1, A2, A4 giữ nguyên tên).

### 8.6 Trạng thái (2026-12-16)

- Pipeline huấn luyện/đánh giá đã hiện thực và kiểm chứng trên CPU (unit tests + smoke test).
- **Chưa chạy thí nghiệm thật nào trên GPU.** Các con số CPU smoke trong `reports/m2-progress.md`
  không phải kết quả thí nghiệm.
- Dữ liệu thô chưa được đưa lên Modal Volume; cần làm một lần trước khi chạy thí nghiệm đầu tiên.
- Thí nghiệm đầu tiên đề xuất: **A2 ResNet-18 pretrained**, seed 42, chờ duyệt.
